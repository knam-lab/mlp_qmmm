"""Packed, heterogeneous-batch E-GNN (PAiNN-inspired QM/MM).

Preserves the original model configuration, parameter names/shapes, radial
bases, message/update equations, electrostatic injection and fitting options.
Species are zero-based indices (not atomic numbers). Packed QM/MM atoms
carry configuration IDs, and configurations may have different sizes/species.
MM masks: positive = active. Coordinates
in Angstrom, MM charges in e; energy gradients are dE/dR, not forces.
Autograd must be enabled during forward, including evaluation.
This is an eager PyTorch implementation, not a TorchScript/compile promise.
Neighbor selection uses per-graph dense distance blocks, then sparse messages;
Coulomb sums use per-graph rectangular blocks. No global all-pairs matrices.

Model defaults retain the original widths and physical pathways. New settings:
  descriptor.factorized_messages: true (algebraically equivalent)
  descriptor.shared_message_mlp: false (changes architecture if enabled)
  descriptor.smooth_message_cutoff: false (legacy cutoff; enable for new MD models)
  local_mm.enabled: false; rc=4.5, n_rbf=16, radial_basis=gaussian,
      rbf_gamma=None, charge_channels= signed, hidden=[64],
      use_scalar=true, use_vector=true, mode=radial
  field_gradient.enabled: false; hidden=[32], use_vector=true
See the companion README for efficient configurations and checkpoint rules.
The hard kmax neighbor cap is discontinuous even with smooth messages.
"""
from __future__ import annotations
from typing import Sequence, Tuple, Dict, Optional, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from mlp_qmmm.b_nn_types.md_physics import (QuinticCutoff, StretchPrior, NuclearRepulsion, options, positive, coulomb_kernel, bound_vectors, smooth_direction)


# ============================================================
# Physics / numerical helpers
# ============================================================
def _coulomb_factor() -> float:
    return 27.2114 * 0.529177249


def _safe_norm(x: Tensor) -> Tensor:
    """Exact Euclidean norm away from zero; finite derivatives at zero.

    Avoid evaluating sqrt at zero even on an inactive torch.where branch.
    The zero branch chooses zero coordinate derivatives at the origin.
    """
    sq = (x * x).sum(dim=-1)
    nonzero = sq != 0
    safe = torch.where(nonzero, sq, torch.ones_like(sq))
    return torch.where(nonzero, safe.sqrt(), torch.zeros_like(sq))


def _group_indices(batch: Tensor, num_graphs: int) -> List[Tensor]:
    order = torch.argsort(batch, stable=True)
    counts = torch.bincount(batch, minlength=num_graphs).tolist()
    return list(order.split(counts))


def _esp_efield_masked(atom_coords: Tensor, charge_coords: Tensor,
                       charges: Tensor, real_mask_bool: Tensor,
                       qm_groups: List[Tensor], mm_groups: List[Tensor], radius: float = 0.0) -> Tuple[Tensor, Tensor]:
    """Exact original Coulomb sums, one rectangular block per graph."""
    phi_parts: List[Tensor] = []
    field_parts: List[Tensor] = []
    for qi, mi in zip(qm_groups, mm_groups):
        mi = mi[real_mask_bool[mi]]
        rij = atom_coords[qi, None, :] - charge_coords[mi][None, :, :]
        inv, inv3, _ = coulomb_kernel((rij * rij).sum(dim=-1), radius)
        q = charges[mi]
        phi_parts.append((q[None, :] * inv).sum(dim=-1) * _coulomb_factor())
        field_parts.append((q[None, :, None] * rij * inv3[..., None]).sum(dim=1) * _coulomb_factor())
    order = torch.cat(qm_groups)
    phi = atom_coords.new_zeros((atom_coords.shape[0],)).index_copy(0, order, torch.cat(phi_parts))
    field = torch.zeros_like(atom_coords).index_copy(0, order, torch.cat(field_parts))
    return phi, field


def _scatter_sum(values: Tensor, center: Tensor, n: int) -> Tensor:
    return values.new_zeros((n,) + values.shape[1:]).index_add(0, center, values)


# ============================================================
# Type-conditioned fitting blocks (grouped species channels)
# ============================================================
class Dense(nn.Module):
    def __init__(
        self,
        num_channels: int,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        activation: bool = False,
        residual: bool = False
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.activation = bool(activation)

        self.weight = nn.Parameter(torch.empty(self.num_channels, self.out_features, self.in_features))
        self.bias: Optional[Tensor]
        if bias:
            self.bias = nn.Parameter(torch.empty(self.num_channels, self.out_features))
        else:
            self.register_parameter("bias", None)

        if residual:
            if self.out_features == self.in_features:
                self._res_mode = 1
            elif self.out_features == 2 * self.in_features:
                self._res_mode = 2
            else:
                raise RuntimeError("Residual shape mismatch")
        else:
            self._res_mode = 0

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for w in self.weight:
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        if self.bias is not None:
            for b, w in zip(self.bias, self.weight):
                fan_in = w.shape[-1]
                bound = 1.0 / math.sqrt(max(int(fan_in), 1))
                nn.init.uniform_(b, -bound, bound)

    def forward(self, x: Tensor, channel: int) -> Tensor:
        """Apply a single species/pair channel to a group of rows."""
        b = self.bias[channel] if self.bias is not None else None
        y = F.linear(x, self.weight[channel], b)
        if self.activation:
            y = torch.tanh(y)
        if self._res_mode == 1:
            y = y + x
        elif self._res_mode == 2:
            y = y + torch.cat([x, x], dim=-1)
        return y


class Sequential(nn.Sequential):
    """Sort/group once per embedding stack, then reuse one weight per group.

    Avoids constructing (N_edges, Cout, Cin) gathered weight tensors.
    One device-to-host count transfer per stack in eager execution.
    """
    def forward(self, input: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        x, channels = input  # (L,Cin), (L,)
        if x.shape[0] == 0:
            for layer in self:
                x = layer(x, 0)
            return x, channels
        order = torch.argsort(channels, stable=True)
        counts = torch.bincount(channels, minlength=self[0].num_channels).tolist()
        ordered = x.index_select(0, order)
        blocks: List[Tensor] = []
        start = 0
        for c, count in enumerate(counts):
            if count == 0:
                continue
            y = ordered.narrow(0, start, count)
            for layer in self:
                y = layer(y, c)
            blocks.append(y)
            start += count
        grouped = torch.cat(blocks, dim=0)
        out = torch.zeros_like(grouped).index_copy(0, order, grouped)
        return out, channels


def _mlp(in_dim: int, out_dim: int, hidden: Sequence[int], *, act: str) -> nn.Module:
    """Shared within this architecture only; preserves Sequential layer keys."""
    layers: List[nn.Module] = []
    dims = [int(in_dim)] + [int(x) for x in hidden] + [int(out_dim)]
    if any(x <= 0 for x in dims):
        raise ValueError("MLP widths must be positive")
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            if act == "silu":
                layers.append(nn.SiLU())
            elif act == "relu":
                layers.append(nn.ReLU())
            else:
                layers.append(nn.Tanh())
    return nn.Sequential(*layers)


# ============================================================
# Radial basis and cutoff
# ============================================================
class CosineCutoff(nn.Module):
    def __init__(self, rc: float):
        super().__init__()
        self.rc = float(rc)

    def forward(self, r: Tensor) -> Tensor:
        x = (r / self.rc).clamp(0.0, 1.0)
        return 0.5 * (torch.cos(math.pi * x) + 1.0) * (r <= self.rc).to(r.dtype)


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int, rc: float, *, gamma: Optional[float] = None):
        super().__init__()
        self.n_rbf = int(n_rbf)
        self.rc = float(rc)
        self.register_buffer("centers", torch.linspace(0.0, self.rc, steps=self.n_rbf, dtype=torch.float32), persistent=False)
        if gamma is None:
            delta = self.rc / max(self.n_rbf - 1, 1)
            gamma = 1.0 / (delta * delta + 1e-12)
        self.gamma = float(gamma)
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("Gaussian gamma must be finite and positive")

    def forward(self, r: Tensor) -> Tensor:
        centers = self.centers.to(r.device).type_as(r)
        diff = r[..., None] - centers
        return torch.exp(-self.gamma * diff * diff)


class BesselRBF(nn.Module):
    def __init__(self, n_rbf: int, rc: float):
        super().__init__()
        self.n_rbf = int(n_rbf)
        self.rc = float(rc)
        self.register_buffer("n", torch.arange(1, self.n_rbf + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("pi", torch.tensor(math.pi, dtype=torch.float32), persistent=False)
        self.norm = float(math.sqrt(2.0 / self.rc))

    def forward(self, r: Tensor) -> Tensor:
        eps = 1e-12
        n = self.n.to(r.device).type_as(r)
        pi = self.pi.to(r.device).type_as(r)
        limit = n * pi / self.rc
        x = r[..., None] * (n * pi) / self.rc
        out = torch.sin(x) / r.clamp_min(eps)[..., None]
        # Rank-independent broadcasting: dense or edge-list distances.
        return torch.where((r > eps)[..., None], out, limit) * self.norm


# ============================================================
# Equivariant message passing (scalar and polar vector channels)
# ============================================================
class MessageMLP(nn.Sequential):
    """Split only the first affine operation; original parameter keys remain."""
    def __init__(self, Cs: int, Er: int, out: int, hidden: Sequence[int], act: str, factorized: bool):
        super().__init__(*list(_mlp(2*Cs+Er+3, out, hidden, act=act).children()))
        self.Cs = Cs
        self.factorized = factorized

    def forward(self, h: Tensor, edge: Tensor, center: Tensor, neighbor: Tensor) -> Tensor:
        if self.factorized:
            w = self[0].weight
            a = F.linear(h, w[:, :self.Cs], None)
            b = F.linear(h, w[:, self.Cs:2*self.Cs], None)
            x = a[center] + b[neighbor] + F.linear(edge, w[:, 2*self.Cs:], self[0].bias)
        else:
            x = self[0](torch.cat((h[center], h[neighbor], edge), dim=-1))
        for i, layer in enumerate(self):
            if i > 0:
                x = layer(x)
        return x


class UnusedMessage(nn.Module):
    def forward(self, h: Tensor, edge: Tensor, center: Tensor, neighbor: Tensor) -> Tensor:
        return edge


class EquivMPNNLayer(nn.Module):
    def __init__(self, *, Cs: int, Cv: int, Er: int, msg_hidden: Sequence[int],
                 upd_hidden: Sequence[int], act: str = "tanh",
                 factorized: bool = True, shared: bool = False):
        super().__init__()
        self.Cs, self.Cv, self.Er = int(Cs), int(Cv), int(Er)
        self.shared = shared
        self.normalize_messages = False
        self.phi_s = MessageMLP(self.Cs, self.Er, self.Cs + (2*self.Cv if shared else 0), msg_hidden, act, factorized)
        # A parameter-free placeholder in shared mode, with a compatible forward signature.
        self.phi_ab = (UnusedMessage() if shared else
                       MessageMLP(self.Cs, self.Er, 2*self.Cv, msg_hidden, act, factorized))
        upd_in = 2 * self.Cs + 3
        self.U_s = _mlp(upd_in, self.Cs, upd_hidden, act=act)
        self.gate = _mlp(upd_in, self.Cv, upd_hidden, act=act)

    @staticmethod
    def _vec_norm(v: Tensor) -> Tensor:
        # Full Frobenius norm over Cartesian AND vector-channel axes.
        return (v * v).sum(dim=1).sum(dim=1).clamp_min(1e-12).sqrt().unsqueeze(-1)

    @staticmethod
    def _vec_dot(v: Tensor, w: Tensor) -> Tensor:
        return (v * w).sum(dim=1).sum(dim=1).unsqueeze(-1)

    def forward(self, h_s: Tensor, h_v: Tensor, center: Tensor, neighbor: Tensor,
                rhat: Tensor, eij: Tensor, weight: Tensor) -> Tuple[Tensor, Tensor]:
        n = h_s.shape[0]
        vi, vj = h_v[center], h_v[neighbor]
        c1 = (vi * vj).sum(dim=(1, 2)).unsqueeze(-1)
        vs = h_v.sum(dim=-1)
        c2 = (vs[center] * rhat).sum(dim=-1, keepdim=True)
        c3 = (vs[neighbor] * rhat).sum(dim=-1, keepdim=True)
        edge = torch.cat((eij, c1, c2, c3), dim=-1)
        out = self.phi_s(h_s, edge, center, neighbor)
        if self.shared:
            m_s, ab = out[..., :self.Cs], out[..., self.Cs:]
        else:
            m_s, ab = out, self.phi_ab(h_s, edge, center, neighbor)
        M_s = _scatter_sum(m_s * weight[..., None], center, n)
        ab = ab * weight[..., None]
        alpha, beta = ab[..., :self.Cv], ab[..., self.Cv:]
        m_v = alpha[..., None, :] * vj + beta[..., None, :] * rhat[..., None]
        M_v = _scatter_sum(m_v, center, n)
        if self.normalize_messages:
            scale = (1.0 + _scatter_sum(weight.square(), center, n)).rsqrt()
            M_s = M_s * scale[:, None]
            M_v = M_v * scale[:, None, None]
        upd = torch.cat([h_s, M_s, self._vec_norm(h_v), self._vec_norm(M_v), self._vec_dot(h_v, M_v)], dim=-1)
        return h_s + self.U_s(upd), h_v + torch.tanh(self.gate(upd))[:, None, :] * M_v


# ============================================================
# QM-QM descriptor and graph selection
# ============================================================
class EquivDescriptor(nn.Module):
    def __init__(self, *, Cs: int, Cv: int, n_layers: int, rc: float, kmax: int,
                 n_rbf: int, msg_hidden: Sequence[int], upd_hidden: Sequence[int],
                 act: str, radial_basis: str = "gaussian", rbf_gamma: Optional[float] = None,
                 factorized: bool = True, shared: bool = False, smooth: bool = False):
        super().__init__()
        self.Cs, self.Cv, self.n_layers = int(Cs), int(Cv), int(n_layers)
        self.rc, self.kmax, self.n_rbf = float(rc), int(kmax), int(n_rbf)
        if min(self.Cs, self.Cv, self.n_rbf) <= 0 or self.n_layers < 0 or self.kmax < 0:
            raise ValueError("Invalid descriptor dimensions, n_layers or kmax")
        if not math.isfinite(self.rc) or self.rc <= 0:
            raise ValueError("rc must be finite and positive")
        self.cutoff = CosineCutoff(self.rc)
        self.smooth = smooth
        self.vector_cap = 0.0
        self.direction_eps = 0.0
        rb = str(radial_basis).lower()
        if rb == "bessel":
            self.rbf = BesselRBF(self.n_rbf, self.rc)
        elif rb == "gaussian":
            self.rbf = GaussianRBF(self.n_rbf, self.rc, gamma=rbf_gamma)
        else:
            raise ValueError("radial_basis must be gaussian or bessel")
        self.layers = nn.ModuleList([
            EquivMPNNLayer(Cs=self.Cs, Cv=self.Cv, Er=self.n_rbf,
                           msg_hidden=msg_hidden, upd_hidden=upd_hidden, act=act,
                           factorized=factorized, shared=shared)
            for _ in range(self.n_layers)
        ])

    def _build_pairs(self, qm_coords: Tensor, qm_groups: List[Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Original directed rc/kmax selection per QM region, with no self-edges.

        Build the discrete neighbor list without storing a coordinate-autograd
        graph for rejected pairs. Recompute differentiable geometry on edges.
        Stable group ordering preserves the input's local atom ordering for topk.
        Distance ties retain PyTorch topk's original tie ambiguity.
        """
        centers: List[Tensor] = []
        neighbors: List[Tensor] = []
        with torch.no_grad():
            for ids in qm_groups:
                x = qm_coords[ids]
                n = ids.numel()
                r = _safe_norm(x[:, None, :] - x[None, :, :])
                base = (~torch.eye(n, device=x.device, dtype=torch.bool)) & (r <= self.rc)
                if self.kmax > 0:
                    r_eff = torch.where(base, r, torch.full_like(r, float("inf")))
                    k = min(self.kmax, max(n - 1, 1))
                    vals, idx = torch.topk(r_eff, k=k, dim=-1, largest=False)
                    base = torch.zeros_like(base).scatter(-1, idx, torch.isfinite(vals)) & base
                i, j = base.nonzero(as_tuple=True)
                centers.append(ids[i])
                neighbors.append(ids[j])
        center, neighbor = torch.cat(centers), torch.cat(neighbors)
        rij = qm_coords[center] - qm_coords[neighbor]
        r = _safe_norm(rij)
        rhat = smooth_direction(rij, r, self.direction_eps)
        return center, neighbor, r, rhat

    def _radial_embed(self, r: Tensor) -> Tensor:
        return self.rbf(r) * self.cutoff(r)[..., None]

    def forward(self, qm_coords: Tensor, h_s: Tensor, h_v: Tensor,
                qm_groups: List[Tensor]) -> Tuple[Tensor, Tensor]:
        if self.n_layers == 0:
            return h_s, h_v
        center, neighbor, r, rhat = self._build_pairs(qm_coords, qm_groups)
        eij = self._radial_embed(r)
        weight = self.cutoff(r) if self.smooth else torch.ones_like(r)
        for layer in self.layers:
            h_s, h_v = layer(h_s, h_v, center, neighbor, rhat, eij, weight)
            h_v = bound_vectors(h_v, self.vector_cap)
        return h_s, h_v


# ============================================================
# Electrostatic feature injection
# ============================================================
class ESPInjector(nn.Module):
    def __init__(self, *, Cs: int, Cv: int, esp_cfg: dict, act: str):
        super().__init__()
        self.Cs, self.Cv = int(Cs), int(Cv)
        self.use_phi = bool(esp_cfg.get("use_phi", True))
        self.use_E = bool(esp_cfg.get("use_E", True))
        self.inject_E_into_v = bool(esp_cfg.get("inject_E_into_v", True))
        self.add_E_norm_to_s = bool(esp_cfg.get("add_E_norm_to_s", True))
        self.Cs_phi = int(esp_cfg.get("Cs_phi", 32))
        self.soft_radius = 0.0
        self.phi_scale = 1.0
        self.electric_scale = 1.0
        self.field_cap = 0.0
        self.phi_mlp = _mlp(1, self.Cs_phi, esp_cfg.get("phi_hidden", [64, 64]), act=act)
        extra_s = (self.Cs_phi if self.use_phi else 0) + (1 if self.use_E and self.add_E_norm_to_s else 0)
        self.s_proj = nn.Linear(self.Cs + extra_s, self.Cs)
        self.E_gate = _mlp(self.Cs + 1, self.Cv, esp_cfg.get("E_gate_hidden", [64, 64]), act=act)

    def forward(self, h_s0: Tensor, h_v0: Tensor, qm_coords: Tensor,
                mm_coords: Tensor, q_eff: Tensor, real_mm: Tensor,
                qm_groups: List[Tensor], mm_groups: List[Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        N = qm_coords.size(0)
        phi_feat = qm_coords.new_zeros((N, self.Cs_phi))
        Enorm = qm_coords.new_zeros((N, 1))
        Evec = qm_coords.new_zeros((N, 3))
        if not (self.use_phi or self.use_E):
            return h_s0, h_v0, phi_feat, Enorm, Evec
        phi, Evec_raw = _esp_efield_masked(qm_coords, mm_coords, q_eff, real_mm, qm_groups, mm_groups, self.soft_radius)
        phi = phi / self.phi_scale
        Evec_raw = bound_vectors(Evec_raw.unsqueeze(-1) / self.electric_scale, self.field_cap).squeeze(-1)
        extras = torch.jit.annotate(List[Tensor], [])
        if self.use_phi:
            phi_feat = self.phi_mlp(phi.unsqueeze(-1))
            extras.append(phi_feat)
        if self.use_E:
            Evec = Evec_raw
            Enorm = _safe_norm(Evec).unsqueeze(-1).clamp_min(1e-12)
            if self.add_E_norm_to_s:
                extras.append(Enorm)
        h_s = self.s_proj(torch.cat([h_s0] + extras, dim=-1)) if len(extras) > 0 else h_s0
        h_v = h_v0
        if self.use_E and self.inject_E_into_v:
            gamma = torch.tanh(self.E_gate(torch.cat([h_s, Enorm], dim=-1)))
            h_v = h_v + gamma[:, None, :] * Evec[:, :, None]
        return h_s, h_v, phi_feat, Enorm, Evec


# ============================================================
# Optional environmental enrichment (independent of global ESP/E)
# ============================================================
class EnvironmentExtras(nn.Module):
    """Aggregate local charge moments before applying atom-wise networks.

    No learned MLP per QM-MM edge. Optional global field-gradient features
    are formed from the full active MM environment. Both paths are additive
    and are exactly zero for an empty MM environment.
    """
    __constants__ = ["enabled", "local_enabled", "field_enabled", "local_scalar", "local_vector", "field_vector", "split_charge"]

    def __init__(self, Cs: int, Cv: int, local: dict, field: dict, act: str):
        super().__init__()
        self.local_enabled = bool(local.get("enabled", False))
        self.field_enabled = bool(field.get("enabled", False))
        self.enabled = self.local_enabled or self.field_enabled
        self.local_scalar = self.local_enabled and bool(local.get("use_scalar", True))
        self.local_vector = self.local_enabled and bool(local.get("use_vector", True))
        self.field_vector = self.field_enabled and bool(field.get("use_vector", True))
        self.rc = float(local.get("rc", 4.5))
        self.n_rbf = int(local.get("n_rbf", 16))
        charge_channels = str(local.get("charge_channels", "signed")).lower()
        if charge_channels not in ("signed", "split"):
            raise ValueError("local_mm.charge_channels must be signed or split")
        self.split_charge = charge_channels == "split"
        self.width = self.n_rbf * (2 if self.split_charge else 1)
        if not math.isfinite(self.rc) or self.rc <= 0 or self.n_rbf <= 0:
            raise ValueError("local_mm.rc and n_rbf must be positive")
        if self.local_enabled and not (self.local_scalar or self.local_vector):
            raise ValueError("Enable at least one local MM scalar/vector path")
        if str(local.get("mode", "radial")) != "radial":
            raise ValueError("local_mm.mode currently supports radial only")
        self.cutoff = CosineCutoff(self.rc)
        rb = str(local.get("radial_basis", "gaussian")).lower()
        if rb == "gaussian":
            gamma = local.get("rbf_gamma", None)
            self.rbf = GaussianRBF(self.n_rbf, self.rc, gamma=None if gamma is None else float(gamma))
        elif rb == "bessel":
            self.rbf = BesselRBF(self.n_rbf, self.rc)
        else:
            raise ValueError("local_mm.radial_basis must be gaussian or bessel")
        self.local_s = (_mlp(self.width, Cs, local.get("hidden", [64]), act=act)
                        if self.local_scalar else nn.Identity())
        self.local_v = (nn.Linear(self.width, Cv, bias=False)
                        if self.local_vector else nn.Identity())
        self.field_scale = float(field.get("scale", 1.0))
        self.electric_scale = float(field.get("electric_scale", 1.0))
        self.field_min_distance = float(field.get("min_distance", 1e-4))
        self.soft_radius = 0.0
        self.direction_eps = 0.0
        if not all(math.isfinite(x) and x > 0 for x in (self.field_scale, self.electric_scale, self.field_min_distance)):
            raise ValueError("field_gradient scales and min_distance must be positive finite")
        self.field_s = (_mlp(2, Cs, field.get("hidden", [32]), act=act)
                        if self.field_enabled else nn.Identity())
        self.field_v = (nn.Linear(1, Cv, bias=False) if self.field_vector else nn.Identity())

    def forward(self, h_s: Tensor, h_v: Tensor, qm: Tensor, mm: Tensor,
                q: Tensor, active: Tensor, qm_groups: List[Tensor],
                mm_groups: List[Tensor]) -> Tuple[Tensor, Tensor]:
        # Inputs here are packed even in the static model. Only this optional
        # pathway uses packing; the static QM-QM descriptor remains dense.
        if not self.enabled:
            return h_s, h_v
        n = qm.size(0)
        scalar_parts = torch.jit.annotate(List[Tensor], [])
        vector_parts = torch.jit.annotate(List[Tensor], [])
        field_s_parts = torch.jit.annotate(List[Tensor], [])
        field_v_parts = torch.jit.annotate(List[Tensor], [])
        for qi, mi0 in zip(qm_groups, mm_groups):
            mi = mi0[active[mi0]]
            x, y, charge = qm[qi], mm[mi], q[mi]
            if self.local_enabled:
                # Discrete topology only, recompute edge geometry with autograd.
                delta = x.detach()[:, None, :] - y.detach()[None, :, :]
                ij = ((delta * delta).sum(dim=-1) <= self.rc*self.rc).nonzero()
                i, j = ij[:, 0], ij[:, 1]
                d = x[i] - y[j]
                r = _safe_norm(d)
                radial_r = ((d*d).sum(dim=-1) + self.direction_eps**2).sqrt() if self.direction_eps > 0.0 else r
                radial = self.rbf(radial_r) * self.cutoff(radial_r)[..., None]
                w = radial * charge[j, None]
                if self.split_charge:
                    w = torch.cat((radial * charge[j,None].clamp_min(0),
                                   radial * (-charge[j,None]).clamp_min(0)), dim=-1)
                if self.local_scalar:
                    scalar_parts.append(w.new_zeros((x.size(0), self.width)).index_add(0, i, w))
                if self.local_vector:
                    rhat = smooth_direction(d, r, self.direction_eps)
                    moment = rhat[..., None] * w[:, None, :]
                    vector_parts.append(w.new_zeros((x.size(0), 3, self.width)).index_add(0, i, moment))
            if self.field_enabled:
                # T_ab = d E_a / d r_b. This is the analytic point-charge
                # tensor away from the minimum-distance guard, not a learned
                # MM multipole. No rank-2 edge tensor is materialized.
                d = x[:, None, :] - y[None, :, :]
                sq = (d*d).sum(dim=-1)
                if self.soft_radius > 0.0:
                    _, b, c = coulomb_kernel(sq, self.soft_radius)
                    z = _coulomb_factor() * charge[None, :] * b
                    zc = _coulomb_factor() * charge[None, :] * c
                    T = (z.sum(dim=-1)[:, None, None] * torch.eye(3, device=x.device, dtype=x.dtype)
                         - torch.einsum("ij,ija,ijb->iab", zc, d, d)) / self.field_scale
                else:
                    inv = sq.clamp_min(self.field_min_distance**2).rsqrt()
                    u = d * inv[..., None]
                    z = _coulomb_factor() * charge[None, :] * inv**3
                    T = (z.sum(dim=-1)[:, None, None] * torch.eye(3, device=x.device, dtype=x.dtype)
                         - 3.0 * torch.einsum("ij,ija,ijb->iab", z, u, u)) / self.field_scale
                E = (z[..., None] * d).sum(dim=1) / self.electric_scale
                TE = torch.bmm(T, E.unsqueeze(-1)).squeeze(-1)
                Tnorm = _safe_norm(T.reshape(x.size(0), 9))
                ETE = (E * TE).sum(dim=-1)
                field_s_parts.append(torch.stack((Tnorm, ETE), dim=-1))
                if self.field_vector:
                    field_v_parts.append(TE.unsqueeze(-1))
        order = torch.cat(qm_groups)
        if self.local_scalar:
            raw = qm.new_zeros((n, self.width)).index_copy(0, order, torch.cat(scalar_parts))
            # Center the MLP at zero: absent environment gives no correction.
            h_s = h_s + (self.local_s(raw) - self.local_s(raw.new_zeros((1,self.width))))
        if self.local_vector:
            raw_v = qm.new_zeros((n,3,self.width)).index_copy(0, order, torch.cat(vector_parts))
            h_v = h_v + self.local_v(raw_v)
        if self.field_enabled:
            fs = qm.new_zeros((n,2)).index_copy(0, order, torch.cat(field_s_parts))
            h_s = h_s + (self.field_s(fs) - self.field_s(fs.new_zeros((1,2))))
            if self.field_vector:
                fv = qm.new_zeros((n,3,1)).index_copy(0, order, torch.cat(field_v_parts))
                h_v = h_v + self.field_v(fv)
        return h_s, h_v


# ============================================================
# Atom-type-conditioned fitting
# ============================================================
class Fitting(nn.Module):
    def __init__(self, n_types: int, in_features: int, neuron: Sequence[int]):
        super().__init__()
        self.n_types = int(n_types)
        self.neuron = [int(x) for x in neuron]
        if not self.neuron or min(self.neuron) <= 0:
            raise ValueError("fitting_net.neuron must contain positive widths")
        layers: List[nn.Module] = [Dense(self.n_types, in_features, self.neuron[0], activation=True)]
        for i in range(len(self.neuron) - 1):
            layers.append(Dense(self.n_types, self.neuron[i], self.neuron[i + 1], activation=True, residual=True))
        layers.append(Dense(self.n_types, self.neuron[-1], 1))
        self.net = Sequential(*layers)

    def forward(self, x: Tensor, channels: Tensor) -> Tensor:
        y, _ = self.net((x, channels))
        return y


# ============================================================
# Model / configuration / derivative heads
# ============================================================
class EIEGNNEquivariantFlex(nn.Module):
    """Packed forward contract shared with DeepPotMMFlex.

    qm_coords (Nq,3), atom_types (Nq,), mm_coords (Nm,3),
    mm_Q/mm_type (Nm,), qm_batch (Nq,), mm_batch (Nm,), num_graphs int.
    Energy is (B,1); gradient/ESP heads preserve packed input order.
    Each configuration must contain >=1 QM atom; MM may be empty.
    Unsorted batch IDs are supported.
    """
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg.get("model", {}) or {}
        dcfg = m.get("descriptor", {}) or {}
        ecfg = m.get("esp", {}) or {}
        fcfg = m.get("fitting_net", {}) or {}
        self.validate_inputs = bool(m.get("validate_inputs", True))
        self.n_types = int(m.get("n_types", dcfg.get("n_types", fcfg.get("n_types", 6))))
        Cs = int(dcfg.get("Cs", 128))
        Cv = int(dcfg.get("Cv", 32))
        act = str(dcfg.get("act", "tanh")).lower()
        if min(self.n_types, Cs, Cv) <= 0:
            raise ValueError("n_types, Cs and Cv must be positive")
        if act not in ("tanh", "silu", "relu"):
            raise ValueError("descriptor.act must be tanh, silu or relu")
        self.type_embed = nn.Embedding(self.n_types, Cs)
        nn.init.normal_(self.type_embed.weight, mean=0.0, std=0.1)
        self.esp_injector = ESPInjector(Cs=Cs, Cv=Cv, esp_cfg=ecfg, act=act)
        self.env_extras = EnvironmentExtras(Cs, Cv, m.get("local_mm", {}) or {},
                                            m.get("field_gradient", {}) or {}, act)
        gamma_val = dcfg.get("rbf_gamma", None)
        rbf_gamma: Optional[float] = float(gamma_val) if gamma_val is not None else None
        self.split_energy = m.get("architecture", "").startswith(("egnn_v04","eie-egnn-v04"))
        depth = int(dcfg.get("n_layers", 3))
        env_depth = int(m.get("md_stability", {}).get("embedding_layers", 2)) if self.split_energy else depth
        if self.split_energy and min(depth, env_depth) < 1:
            raise ValueError("Both v0.4 branches require at least one layer")
        self.descriptor = EquivDescriptor(
            Cs=Cs, Cv=Cv, n_layers=env_depth,
            rc=float(dcfg.get("rc", 6.0)), kmax=int(dcfg.get("kmax", 0)),
            n_rbf=int(dcfg.get("n_rbf", 32)),
            msg_hidden=tuple(dcfg.get("msg_hidden", [256, 256])),
            upd_hidden=tuple(dcfg.get("upd_hidden", [256, 256])),
            act=act, radial_basis=str(dcfg.get("radial_basis", "gaussian")), rbf_gamma=rbf_gamma,
            factorized=bool(dcfg.get("factorized_messages", True)),
            shared=bool(dcfg.get("shared_message_mlp", False)),
            smooth=bool(dcfg.get("smooth_message_cutoff", False)),
        )
        self.intrinsic = EquivDescriptor(
            Cs=Cs, Cv=Cv, n_layers=depth,
            rc=float(dcfg.get("rc", 6.0)), kmax=int(dcfg.get("kmax", 0)),
            n_rbf=int(dcfg.get("n_rbf", 32)),
            msg_hidden=tuple(dcfg.get("msg_hidden", [256, 256])),
            upd_hidden=tuple(dcfg.get("upd_hidden", [256, 256])),
            act=act, radial_basis=str(dcfg.get("radial_basis", "gaussian")), rbf_gamma=rbf_gamma,
            factorized=bool(dcfg.get("factorized_messages", True)),
            shared=bool(dcfg.get("shared_message_mlp", False)),
            smooth=bool(dcfg.get("smooth_message_cutoff", False)),
        ) if self.split_energy else None
        md = options(cfg)
        if md.get("quintic_cutoff", False):
            self.descriptor.cutoff = QuinticCutoff(self.descriptor.rc)
            self.env_extras.cutoff = QuinticCutoff(self.env_extras.rc)
        self.md_enabled = bool(md)
        if md.get("stretch_pairs"):
            raise ValueError("Fixed stretch pairs require static E-GNN")
        self.repulsion = NuclearRepulsion(cfg, self.n_types, md)
        self.vector_cap = 0.0
        if md:
            soft = positive(md.get("electrostatic_radius", .8), "electrostatic_radius", True)
            eps = positive(md.get("direction_eps", .05), "direction_eps", True)
            self.vector_cap = positive(md.get("vector_cap", 5.0), "vector_cap", True)
            self.esp_injector.soft_radius = self.env_extras.soft_radius = soft
            self.esp_injector.phi_scale = positive(md.get("phi_scale", 10.0), "phi_scale")
            self.esp_injector.electric_scale = positive(md.get("electric_scale", 5.0), "electric_scale")
            self.esp_injector.field_cap = positive(md.get("field_cap", 5.0), "field_cap", True)
            self.descriptor.direction_eps = self.env_extras.direction_eps = eps
            self.descriptor.vector_cap = self.vector_cap
            for layer in self.descriptor.layers:
                layer.normalize_messages = bool(md.get("normalize_messages", True))
        if self.intrinsic is not None:
            self.intrinsic.cutoff = QuinticCutoff(self.intrinsic.rc)
            self.intrinsic.direction_eps = self.descriptor.direction_eps
            self.intrinsic.vector_cap = self.vector_cap
            for layer in self.intrinsic.layers:
                layer.normalize_messages = bool(md.get("normalize_messages", True))
        self.intrinsic_fit = Fitting(self.n_types, Cs+Cv, tuple(fcfg.get("neuron", [240,240,240]))) if self.split_energy else None
        inv_cfg = fcfg.get("extra_invariants", {}) or {}
        espf_cfg = fcfg.get("extra_esp_features", {}) or {}
        self.fit_use_v_norm = bool(inv_cfg.get("use_v_norm", True))
        self.fit_use_v_sum_norm = bool(inv_cfg.get("use_v_sum_norm", False))
        self.fit_use_v2 = bool(inv_cfg.get("use_v2", False))
        self.fit_add_phi_feat = bool(espf_cfg.get("add_phi_feat", False))
        self.fit_add_E_norm = bool(espf_cfg.get("add_E_norm", False))
        self.fit_add_vsum_dot_Ehat = bool(espf_cfg.get("add_vsum_dot_Ehat", False))
        fit_in = Cs
        if self.fit_use_v_norm:
            fit_in += Cv
        if self.fit_use_v_sum_norm:
            fit_in += 1
        if self.fit_use_v2:
            fit_in += 1
        if self.fit_add_phi_feat:
            fit_in += self.esp_injector.Cs_phi
        if self.fit_add_E_norm:
            fit_in += 1
        if self.fit_add_vsum_dot_Ehat:
            fit_in += 1
        self.fitting = Fitting(self.n_types, fit_in, tuple(fcfg.get("neuron", [240, 240, 240])))


    def _conditioned(self, qm_coords: Tensor, ch: Tensor, h_s0: Tensor, h_v0: Tensor,
                     mm_coords: Tensor, q_eff: Tensor, real_mm: Tensor, qm_groups: List[Tensor], mm_groups: List[Tensor]) -> Tensor:
        h_s, h_v, phi_feat, Enorm, Evec = self.esp_injector(h_s0, h_v0, qm_coords, mm_coords, q_eff, real_mm, qm_groups, mm_groups)
        if self.env_extras.enabled:
            h_s, h_v = self.env_extras(h_s, h_v, qm_coords, mm_coords, q_eff, real_mm, qm_groups, mm_groups)
        h_s, h_v = self.descriptor(qm_coords, h_s, bound_vectors(h_v, self.vector_cap), qm_groups)
        parts = torch.jit.annotate(List[Tensor], [h_s])
        v = h_v
        if self.fit_use_v_norm:
            parts.append((v * v).sum(dim=1).clamp_min(1e-12).sqrt())
        if self.fit_use_v_sum_norm:
            parts.append(_safe_norm(v.sum(dim=2)).unsqueeze(-1).clamp_min(1e-12))
        if self.fit_use_v2:
            parts.append((v * v).sum(dim=1).sum(dim=1, keepdim=True))
        if self.fit_add_phi_feat:
            parts.append(phi_feat)
        if self.fit_add_E_norm:
            parts.append(Enorm)
        if self.fit_add_vsum_dot_Ehat:
            Ehat = Evec / Enorm.clamp_min(1e-12)
            parts.append((v.sum(dim=2) * Ehat).sum(dim=-1, keepdim=True))
        feats = torch.cat(parts, dim=-1)
        return self.fitting(feats, ch)

    def _validate_inputs(self, qm_coords: Tensor, atom_types: Tensor,
                         mm_coords: Tensor, mm_Q: Tensor, mm_type: Tensor,
                         qm_batch: Tensor, mm_batch: Tensor, num_graphs: int) -> None:
        if not isinstance(num_graphs, int) or num_graphs < 1:
            raise ValueError("num_graphs must be a positive integer")
        if qm_coords.ndim != 2 or qm_coords.shape[1] != 3:
            raise ValueError("qm_coords must have shape (Nq,3)")
        if mm_coords.ndim != 2 or mm_coords.shape[1] != 3:
            raise ValueError("mm_coords must have shape (Nm,3)")
        nq, nm = qm_coords.shape[0], mm_coords.shape[0]
        if atom_types.shape != (nq,) or qm_batch.shape != (nq,):
            raise ValueError("atom_types and qm_batch must have shape (Nq,)")
        if mm_Q.shape != (nm,) or mm_type.shape != (nm,) or mm_batch.shape != (nm,):
            raise ValueError("mm_Q, mm_type and mm_batch must have shape (Nm,)")
        if any(t.device != qm_coords.device for t in (atom_types, mm_coords, mm_Q, mm_type, qm_batch, mm_batch)):
            raise ValueError("All inputs must be on the same device")
        if not qm_coords.is_floating_point() or mm_coords.dtype != qm_coords.dtype or mm_Q.dtype != qm_coords.dtype:
            raise TypeError("Coordinates and MM charges must have the same floating dtype")
        for t in (atom_types, qm_batch, mm_batch):
            if t.dtype not in (torch.int32, torch.int64):
                raise TypeError("Type and batch indices must be integers")
        n_types = self.n_types
        if bool(((atom_types < 0) | (atom_types >= n_types)).any()):
            raise ValueError("atom_types outside configured type index range")
        for batch in (qm_batch, mm_batch):
            if bool(((batch < 0) | (batch >= num_graphs)).any()):
                raise ValueError("Batch IDs must be in [0, num_graphs)")
        if bool((torch.bincount(qm_batch.long(), minlength=num_graphs) == 0).any()):
            raise ValueError("Every graph must contain at least one QM atom")

    supports_optional_mm_esp = True

    def forward(self, qm_coords: Tensor, atom_types: Tensor, mm_coords: Tensor,
                mm_Q: Tensor, mm_type: Tensor, qm_batch: Tensor,
                mm_batch: Tensor, num_graphs: int, *, compute_mm_esp: bool = True) -> Dict[str, Tensor]:
        if self.validate_inputs:
            self._validate_inputs(qm_coords, atom_types, mm_coords, mm_Q, mm_type, qm_batch, mm_batch, num_graphs)
        if self.md_enabled:
            if not bool(torch.isfinite(qm_coords).all()) or not bool(torch.isfinite(mm_type).all()):
                raise ValueError("Nonfinite QM coordinates or MM mask")
            active = mm_type > 0
            if not bool(torch.isfinite(mm_coords[active]).all()) or not bool(torch.isfinite(mm_Q[active]).all()):
                raise ValueError("Nonfinite active MM coordinates or charges")
        qm_coords = qm_coords.requires_grad_(True)
        mm_coords = mm_coords.requires_grad_(True)
        if compute_mm_esp:
            mm_Q = mm_Q.requires_grad_(True)
        ch = atom_types.long()
        qm_batch, mm_batch = qm_batch.long(), mm_batch.long()
        real_mm = mm_type > 0
        q_eff = torch.where(real_mm, mm_Q, torch.zeros_like(mm_Q))
        qm_groups = _group_indices(qm_batch, num_graphs)
        mm_groups = _group_indices(mm_batch, num_graphs)
        h_s0 = self.type_embed(ch)
        h_v0 = qm_coords.new_zeros((qm_coords.size(0), 3, self.descriptor.Cv))
        if self.intrinsic is not None:
            h_s0, h_v0 = self.intrinsic(qm_coords, h_s0, h_v0, qm_groups)
        atom_E = self._conditioned(qm_coords, ch, h_s0, h_v0, mm_coords, q_eff, real_mm, qm_groups, mm_groups)
        energy = _scatter_sum(atom_E, qm_batch, num_graphs)
        intrinsic_E = torch.zeros_like(energy)
        embedding_E = torch.zeros_like(energy)
        if self.intrinsic_fit is not None:
            # Same conditioned head with an empty MM environment defines the zero.
            empty_groups = torch.jit.annotate(List[Tensor], [])
            for group in mm_groups:
                empty_groups.append(group[:0])
            ref = self._conditioned(qm_coords, ch, h_s0, h_v0,
                                    mm_coords[:0], q_eff[:0], real_mm[:0], qm_groups, empty_groups)
            norms = (h_v0.square().sum(dim=1) + 1e-12).sqrt()
            bare = self.intrinsic_fit(torch.cat([h_s0, norms], -1), ch)
            intrinsic_E = _scatter_sum(bare, qm_batch, num_graphs)
            embedding_E = _scatter_sum((atom_E - ref), qm_batch, num_graphs)
            energy = intrinsic_E + embedding_E
        network_energy = energy
        if self.repulsion.enabled:
            prior = [self.repulsion(qm_coords[ids].unsqueeze(0), ch[ids]) for ids in qm_groups]
            energy = energy + torch.cat(prior, dim=0)
        inputs = [qm_coords, mm_coords]
        if compute_mm_esp:
            inputs.append(q_eff)
        grads = torch.autograd.grad(
            outputs=[energy.sum()], inputs=inputs,
            retain_graph=self.training, create_graph=self.training, allow_unused=True,
        )
        g_qm_opt, g_R_opt = grads[:2]
        g_qm = g_qm_opt if g_qm_opt is not None else torch.zeros_like(qm_coords)
        g_R = g_R_opt if g_R_opt is not None else torch.zeros_like(mm_coords)
        g_R_masked = torch.where(real_mm.unsqueeze(-1), g_R, torch.zeros_like(g_R))
        if self.md_enabled and (not bool(torch.isfinite(energy).all()) or not bool(torch.isfinite(g_qm).all()) or not bool(torch.isfinite(g_R_masked).all())):
            raise ValueError("Nonfinite E-GNN energy/gradient; inspect geometry and training coverage")
        valid = real_mm & (mm_Q.abs() > 0)
        safe_q = torch.where(valid, mm_Q, torch.ones_like(mm_Q))
        mm_esp_grad = (g_R_masked / safe_q.unsqueeze(-1)) * valid.unsqueeze(-1).to(g_R.dtype)
        result = {
            "energy": energy, "dE": energy,
            "qm_grad": g_qm, "qm_grad_high": g_qm, "qm_grad_low": g_qm, "qm_dgrad": g_qm,
            "mm_grad": g_R_masked, "mm_grad_high": g_R_masked, "mm_grad_low": g_R_masked, "mm_dgrad": g_R_masked,
            "mm_espgrad_d": mm_esp_grad,
            "mm_espgrad_high": mm_esp_grad, "mm_espgrad_low": mm_esp_grad,
        }
        if compute_mm_esp:
            charge_grad = grads[2]
            if charge_grad is None:
                charge_grad = torch.zeros_like(q_eff)
            result["mm_esp"] = torch.where(real_mm, charge_grad, 0.)
        if self.split_energy:
            result["intrinsic_energy"] = intrinsic_E
            result["embedding_energy"] = embedding_E
            result["pair_energy"] = energy - network_energy
        return result
