from __future__ import annotations

"""Self-contained V5 model with conservative MD safeguards.

All physical quantities use eV, Angstrom, elementary charge. No force clipping.
The optional screened nuclear prior is for a full energy, not a delta target.
"""
from typing import Dict
import math
import torch
from torch import Tensor, nn

# Covalent radii in Angstrom, common biomolecular/metal elements. These are
# switch-length heuristics, not equilibrium bond lengths or fitted parameters.
_RADII = {
    1: 0.31,
    2: 0.28,
    3: 1.28,
    4: 0.96,
    5: 0.84,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    10: 0.58,
    11: 1.66,
    12: 1.41,
    13: 1.21,
    14: 1.11,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    18: 1.06,
    19: 2.03,
    20: 1.76,
    21: 1.70,
    22: 1.60,
    23: 1.53,
    24: 1.39,
    25: 1.39,
    26: 1.32,
    27: 1.26,
    28: 1.24,
    29: 1.32,
    30: 1.22,
    31: 1.22,
    32: 1.20,
    33: 1.19,
    34: 1.20,
    35: 1.20,
    36: 1.16,
    42: 1.54,
    44: 1.46,
    46: 1.39,
    47: 1.45,
    48: 1.44,
    53: 1.39,
    74: 1.62,
    78: 1.36,
    79: 1.36,
    80: 1.32,
}


def positive(value, name: str, allow_zero: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ValueError(
            f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}"
        )
    return v


def contact_rows(spec: str):
    """Z1 Z2 cutoff_A stiffness_eV_per_A2. Symmetric, no topology assumptions."""
    result = {}
    if spec.strip():
        for row in spec.split(";"):
            fields = row.split()
            if len(fields) != 4:
                raise ValueError(
                    "Each contact needs Z1 Z2 cutoff_A stiffness_eV_per_A2"
                )
            pair = tuple(sorted(map(int, fields[:2])))
            if pair in result or any(z not in _RADII for z in pair):
                raise ValueError("Duplicate or unsupported contact species")
            result[pair] = (
                positive(fields[2], "contact cutoff"),
                positive(fields[3], "contact stiffness"),
            )
    return result


def validate_contacts(o: dict):
    spec = o.get("contact_pairs", "")
    switches = contact_rows(o.get("core_switches", ""))
    for on, off in switches.values():
        if on >= off:
            raise ValueError("Core switches require 0 < full_A < zero_A")
    if switches or spec.strip() or o.get("pair_readout", False):
        if not o.get("enabled") or not o.get("repulsion", True):
            raise ValueError(
                "Contact architecture requires MD conditioning and full nuclear repulsion"
            )
        contact_rows(spec)


def coulomb_kernel(sq: Tensor, radius: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return K, -2 dK/ds, 4 d²K/ds² (s=r²).

    A fourth-order Taylor polynomial in s/rc²-1 inside rc matches 1/r
    and four derivatives at rc. Outside rc Coulomb is EXACT. At r=0
    all three coefficients are finite. The third output is unused and zero in legacy mode. Field = B*r, dField/dr=B*I-C*rr.
    """
    if radius <= 0.0:
        inv = sq.clamp_min(1e-24).rsqrt()
        return inv, inv * inv * inv, torch.zeros_like(inv)
    a2 = radius * radius
    inv = torch.where(sq < a2, torch.full_like(sq, a2), sq).rsqrt()
    u = torch.where(sq < a2, 1.0 - sq / a2, torch.zeros_like(sq))
    k = (1.0 + u * (0.5 + u * (0.375 + u * (0.3125 + u * 0.2734375)))) / radius
    b = (1.0 + u * (1.5 + u * (1.875 + u * 2.1875))) / (radius**3)
    c = (3.0 + u * (7.5 + u * 13.125)) / (radius**5)
    inside = sq < a2
    return (
        torch.where(inside, k, inv),
        torch.where(inside, b, inv**3),
        torch.where(inside, c, 3.0 * inv**5),
    )


def bound_vectors(v: Tensor, cap: float) -> Tensor:
    # Cartesian axis is penultimate in both layouts. Smooth radial map,
    # preserves equivariance and avoids singular norm derivatives at zero.
    if cap <= 0.0:
        return v
    return v * (1.0 + (v * v).sum(dim=-2, keepdim=True) / (cap * cap)).rsqrt()


def smooth_direction(d: Tensor, r: Tensor, eps: float) -> Tensor:
    if eps <= 0.0:
        return d / r.clamp_min(1e-12)[..., None]
    return d * ((d * d).sum(dim=-1, keepdim=True) + eps * eps).rsqrt()


class NuclearRepulsion(nn.Module):
    """Pairwise ZBL, switched to zero with a C2 quintic envelope.

    Call with (B,N,3) and a shared species-index vector. Packed model calls
    once per graph. Nonpersistent fixed buffers preserve old state_dict keys.
    """

    def __init__(self, cfg: dict, n_types: int, o: dict):
        super().__init__()
        self.enabled = bool(o.get("repulsion", True)) if o else False
        self.on = positive(o.get("repulsion_on", 0.55), "repulsion_on")
        self.off = positive(o.get("repulsion_off", 0.75), "repulsion_off")
        self.scale = positive(o.get("repulsion_scale", 1.0), "repulsion_scale")
        if not self.on < self.off <= 1.0:
            raise ValueError("Require 0 < repulsion_on < repulsion_off <= 1")
        species = cfg.get("trainer", {}).get("species")
        z = torch.zeros(n_types)
        r = torch.zeros(n_types)
        if self.enabled:
            if (
                not species
                or len(species) > n_types
                or len(set(species)) != len(species)
            ):
                raise ValueError(
                    "MD repulsion requires resolved trainer.species in exact index order"
                )
            for i, elem in enumerate(species):
                if elem not in _RADII:
                    raise ValueError(
                        f"No covalent switch radius for Z={elem}; extend the table or disable repulsion"
                    )
                z[i], r[i] = elem, _RADII[elem]
        self.register_buffer("z", z, persistent=False)
        self.register_buffer("radius", r, persistent=False)
        switches = contact_rows(o.get("core_switches", ""))
        self.custom_switch = bool(switches)
        radii = r[:, None] + r[None, :]
        limits = torch.stack([self.on * radii, self.off * radii], -1)
        for (a, b), (on, off) in switches.items():
            if not self.enabled or a not in species or b not in species:
                raise ValueError(
                    "Core overrides need active repulsion and matching species"
                )
            i, j = list(species).index(a), list(species).index(b)
            limits[i, j] = limits[j, i] = torch.tensor([on, off])
        self.register_buffer("limits", limits, persistent=False)
        validate_contacts(o)
        rows = contact_rows(o.get("contact_pairs", ""))
        self.contacts = bool(rows)
        self.learn_pairs = bool(o.get("pair_readout", False))
        table = torch.zeros((n_types, n_types, 2), dtype=torch.float64)
        for (za, zb), params in rows.items():
            if za not in species or zb not in species:
                raise ValueError(
                    f"Contact pair {za}, {zb} missing from trainer.species"
                )
            ia, ib = list(species).index(za), list(species).index(zb)
            table[ia, ib] = table[ib, ia] = torch.tensor(params, dtype=table.dtype)
        self.register_buffer("walls", table, persistent=False)
        # One trainable radial function per unordered pair. Zero initialization
        # starts the residual at zero and preserves the initial core potential.
        bins = (
            24
            if cfg.get("model", {})
            .get("architecture", "")
            .startswith(("egnn_v04", "eie-egnn-v04", "eie-egnn-v05"))
            else 16
        )
        coeff = (
            torch.zeros((n_types * (n_types + 1) // 2, bins))
            if self.learn_pairs
            else torch.empty(0, 16)
        )
        if self.learn_pairs:
            self.pair_coeff = nn.Parameter(coeff)
        else:
            self.register_buffer("pair_coeff", coeff, persistent=False)
        self.register_buffer(
            "centers",
            torch.arange(1, bins + 1, dtype=torch.float32) * (4.0 / bins),
            persistent=False,
        )

    def forward(self, x: Tensor, ch: Tensor) -> Tensor:
        if not self.enabled:
            return x.new_zeros((x.size(0), 1))
        z = self.z[ch].type_as(x)
        rad = self.radius[ch].type_as(x)
        if bool((z <= 0).any()):
            raise ValueError("Unused species channel passed to nuclear repulsion")
        ij = torch.triu_indices(x.size(1), x.size(1), 1, device=x.device)
        i, j = ij[0], ij[1]
        delta = x[:, i, :] - x[:, j, :]
        sq = (delta * delta).sum(dim=-1)
        if bool((sq < 1e-12).any()):
            raise ValueError(
                "Overlapping QM nuclei (< 1e-6 Angstrom): abort, do not integrate"
            )
        r = sq.sqrt()
        zi, zj = z[i], z[j]
        a = 0.46850 / (zi.pow(0.23) + zj.pow(0.23))
        t = r / a
        screen = (
            0.1818 * torch.exp(-3.2 * t)
            + 0.5099 * torch.exp(-0.9423 * t)
            + 0.2802 * torch.exp(-0.4029 * t)
            + 0.02817 * torch.exp(-0.2016 * t)
        )
        radii = rad[i] + rad[j]
        if self.custom_switch:
            lim = self.limits[ch[i], ch[j]].type_as(x)
            u = ((r - lim[:, 0]) / (lim[:, 1] - lim[:, 0])).clamp(0.0, 1.0)
        else:
            u = ((r - self.on * radii) / ((self.off - self.on) * radii)).clamp(0.0, 1.0)
        # Stable polynomial near u=1, exactly zero outside the switch.
        switch = (1.0 - u) ** 3 * (1.0 + 3.0 * u + 6.0 * u * u)
        energy = self.scale * 14.399645478 * zi * zj * screen / r * switch
        if self.contacts:
            params = self.walls[ch[i], ch[j]].type_as(x)
            # C2 onset, asymptotically quadratic in compression.
            d = (params[:, 0] - r).clamp_min(0.0)
            energy = energy + 0.5 * params[:, 1] * d**3 / (d + 0.1)
        if self.learn_pairs:
            hi = torch.maximum(ch[i], ch[j])
            lo = torch.minimum(ch[i], ch[j])
            index = hi * (hi + 1) // 2 + lo
            weights = 0.25 * torch.tanh(self.pair_coeff)[index].type_as(x)
            basis = torch.exp(
                -(((r.unsqueeze(-1) - self.centers.type_as(x)) / 0.20) ** 2)
            )
            v = (r / 4.0).clamp(0.0, 1.0)
            envelope = (1.0 - v) ** 3 * (1.0 + 3.0 * v + 6.0 * v * v)
            energy = energy + envelope * (weights * basis).sum(-1)
        return energy.sum(dim=1, keepdim=True)


class QuinticCutoff(nn.Module):
    """C2 compact envelope, evaluated in factored form near the cutoff."""

    def __init__(self, rc: float):
        super().__init__()
        self.rc = positive(rc, "rc")

    def forward(self, r: Tensor) -> Tensor:
        t = (r / self.rc).clamp(0.0, 1.0)
        return (1.0 - t) ** 3 * (1.0 + 3.0 * t + 6.0 * t * t)


from typing import Sequence, Tuple, Optional, List
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Physics / numerical helpers
# ============================================================


def _safe_norm(x: Tensor) -> Tensor:
    """Exact Euclidean norm away from zero; finite derivatives at zero.

    Avoid evaluating sqrt at zero even on an inactive torch.where branch.
    The zero branch chooses zero coordinate derivatives at the origin.
    """
    sq = (x * x).sum(dim=-1)
    nonzero = sq != 0
    safe = torch.where(nonzero, sq, torch.ones_like(sq))
    return torch.where(nonzero, safe.sqrt(), torch.zeros_like(sq))


# ============================================================
# Type-conditioned fitting blocks (historical dense layout)
# ============================================================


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
        self.register_buffer(
            "centers",
            torch.linspace(0.0, self.rc, steps=self.n_rbf, dtype=torch.float32),
            persistent=False,
        )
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
        self.register_buffer(
            "n", torch.arange(1, self.n_rbf + 1, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "pi", torch.tensor(math.pi, dtype=torch.float32), persistent=False
        )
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

    def __init__(
        self,
        Cs: int,
        Er: int,
        out: int,
        hidden: Sequence[int],
        act: str,
        factorized: bool,
    ):
        super().__init__(*list(_mlp(2 * Cs + Er + 3, out, hidden, act=act).children()))
        self.Cs = Cs
        self.factorized = factorized

    def forward(self, h: Tensor, edge: Tensor) -> Tensor:
        if self.factorized:
            w = self[0].weight
            a = F.linear(h, w[:, : self.Cs], None)
            b = F.linear(h, w[:, self.Cs : 2 * self.Cs], None)
            x = (
                a[:, :, None, :]
                + b[:, None, :, :]
                + F.linear(edge, w[:, 2 * self.Cs :], self[0].bias)
            )
        else:
            B, N, _ = h.shape
            x = self[0](
                torch.cat(
                    (
                        h[:, :, None, :].expand(B, N, N, self.Cs),
                        h[:, None, :, :].expand(B, N, N, self.Cs),
                        edge,
                    ),
                    dim=-1,
                )
            )
        for i, layer in enumerate(self):
            if i > 0:
                x = layer(x)
        return x


class UnusedMessage(nn.Module):
    def forward(self, h: Tensor, edge: Tensor) -> Tensor:
        return edge


class EquivMPNNLayer(nn.Module):
    def __init__(
        self,
        *,
        Cs: int,
        Cv: int,
        Er: int,
        msg_hidden: Sequence[int],
        upd_hidden: Sequence[int],
        act: str = "tanh",
        factorized: bool = True,
        shared: bool = False,
    ):
        super().__init__()
        self.Cs, self.Cv, self.Er = int(Cs), int(Cv), int(Er)
        self.shared = shared
        self.normalize_messages = False
        self.phi_s = MessageMLP(
            self.Cs,
            self.Er,
            self.Cs + (2 * self.Cv if shared else 0),
            msg_hidden,
            act,
            factorized,
        )
        # A parameter-free placeholder in shared mode, with a compatible forward signature.
        self.phi_ab = (
            UnusedMessage()
            if shared
            else MessageMLP(self.Cs, self.Er, 2 * self.Cv, msg_hidden, act, factorized)
        )
        upd_in = 2 * self.Cs + 3
        self.U_s = _mlp(upd_in, self.Cs, upd_hidden, act=act)
        self.gate = _mlp(upd_in, self.Cv, upd_hidden, act=act)

    @staticmethod
    def _vec_norm(v: Tensor) -> Tensor:
        return (v * v).sum(dim=2).sum(dim=2).clamp_min(1e-12).sqrt().unsqueeze(-1)

    @staticmethod
    def _vec_dot(v: Tensor, w: Tensor) -> Tensor:
        return (v * w).sum(dim=2).sum(dim=2).unsqueeze(-1)

    def forward(
        self, h_s: Tensor, h_v: Tensor, rhat: Tensor, eij: Tensor, weight: Tensor
    ) -> Tuple[Tensor, Tensor]:
        B, N, _ = h_s.shape
        vf = h_v.reshape(B, N, 3 * self.Cv)
        c1 = torch.bmm(vf, vf.transpose(1, 2)).unsqueeze(-1)
        vs = h_v.sum(dim=-1)
        c2 = (vs[:, :, None, :] * rhat).sum(dim=-1, keepdim=True)
        c3 = (vs[:, None, :, :] * rhat).sum(dim=-1, keepdim=True)
        edge = torch.cat((eij, c1, c2, c3), dim=-1)
        out = self.phi_s(h_s, edge)
        if self.shared:
            m_s, ab = out[..., : self.Cs], out[..., self.Cs :]
        else:
            m_s, ab = out, self.phi_ab(h_s, edge)
        M_s = (m_s * weight[..., None]).sum(dim=2)
        ab = ab * weight[..., None]
        alpha, beta = ab[..., : self.Cv], ab[..., self.Cv :]
        # Contract neighbors directly, avoiding (B,N,N,3,Cv) messages.
        M_v = torch.einsum("bijc,bjkc->bikc", alpha, h_v) + torch.einsum(
            "bijc,bijk->bikc", beta, rhat
        )
        if self.normalize_messages:
            scale = (1.0 + weight.square().sum(dim=2)).rsqrt()
            M_s = M_s * scale[..., None]
            M_v = M_v * scale[..., None, None]
        upd = torch.cat(
            [
                h_s,
                M_s,
                self._vec_norm(h_v),
                self._vec_norm(M_v),
                self._vec_dot(h_v, M_v),
            ],
            dim=-1,
        )
        return h_s + self.U_s(upd), h_v + torch.tanh(self.gate(upd))[
            :, :, None, :
        ] * M_v


# ============================================================
# QM-QM descriptor and graph selection
# ============================================================
class EquivDescriptor(nn.Module):
    def __init__(
        self,
        *,
        Cs: int,
        Cv: int,
        n_layers: int,
        rc: float,
        kmax: int,
        n_rbf: int,
        msg_hidden: Sequence[int],
        upd_hidden: Sequence[int],
        act: str,
        radial_basis: str = "gaussian",
        rbf_gamma: Optional[float] = None,
        factorized: bool = True,
        shared: bool = False,
        smooth: bool = False,
    ):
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
        self.layers = nn.ModuleList(
            [
                EquivMPNNLayer(
                    Cs=self.Cs,
                    Cv=self.Cv,
                    Er=self.n_rbf,
                    msg_hidden=msg_hidden,
                    upd_hidden=upd_hidden,
                    act=act,
                    factorized=factorized,
                    shared=shared,
                )
                for _ in range(self.n_layers)
            ]
        )

    def _build_pairs(self, qm_coords: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        B, N, _ = qm_coords.shape
        rij = qm_coords[:, :, None, :] - qm_coords[:, None, :, :]
        r = _safe_norm(rij)
        eye = torch.eye(N, device=qm_coords.device, dtype=torch.bool)[None, :, :]
        base = (~eye) & (r <= self.rc)
        if self.kmax > 0:
            r_eff = torch.where(base, r, torch.full_like(r, float("inf")))
            k = min(self.kmax, max(N - 1, 1))
            vals, idx = torch.topk(r_eff, k=k, dim=-1, largest=False)
            pair_mask = (
                torch.zeros_like(base.expand_as(r)).scatter(
                    -1, idx, torch.isfinite(vals)
                )
                & base
            )
        else:
            pair_mask = base
        rhat = smooth_direction(rij, r, self.direction_eps)
        rhat = torch.where(pair_mask[..., None], rhat, torch.zeros_like(rhat))
        return r, rhat, pair_mask

    def _radial_embed(self, r: Tensor) -> Tensor:
        return self.rbf(r) * self.cutoff(r)[..., None]

    def forward(
        self, qm_coords: Tensor, h_s: Tensor, h_v: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if self.n_layers == 0:
            return h_s, h_v
        r, rhat, pair_mask = self._build_pairs(qm_coords)
        eij = self._radial_embed(r)
        weight = pair_mask.to(r.dtype)
        if self.smooth:
            weight = weight * self.cutoff(r)
        for layer in self.layers:
            h_s, h_v = layer(h_s, h_v, rhat, eij, weight)
            h_v = bound_vectors(h_v, self.vector_cap)
        return h_s, h_v


# ============================================================
# Electrostatic feature injection
# ============================================================
"""Separable angular correlation with equivalent explicit and moment reductions."""

from torch import nn


def moments(w: Tensor, u: Tensor) -> Tensor:
    # w [B,I,J,C], u [B,I,J,3]. Subtract diagonal before halving.
    n2 = u.square().sum(-1, keepdim=True)
    w2 = w.square()
    m1 = w.transpose(-1, -2) @ u
    uu = (u.unsqueeze(-1) * u.unsqueeze(-2)).flatten(-2)
    m2 = w.transpose(-1, -2) @ uu
    return 0.5 * torch.cat(
        [
            w.sum(2).square() - w2.sum(2),
            m1.square().sum(-1) - (w2 * n2).sum(2),
            m2.square().sum(-1) - (w2 * n2.square()).sum(2),
        ],
        -1,
    )


def explicit(w: Tensor, u: Tensor) -> Tensor:
    # Reference implementation. Diagonal (center) weights are exactly zero.
    ij = torch.triu_indices(w.size(2), w.size(2), 1, device=w.device)
    j, k = ij[0], ij[1]
    p = w.index_select(2, j) * w.index_select(2, k)
    c = (u.index_select(2, j) * u.index_select(2, k)).sum(-1, keepdim=True)
    return torch.cat([p.sum(2), (p * c).sum(2), (p * c.square()).sum(2)], -1)


class Angular(nn.Module):
    def __init__(self, s, r, width, method):
        super().__init__()
        self.edge = nn.Linear(r, width)
        self.neighbor = nn.Linear(s, width, bias=False)
        self.mix = nn.Sequential(nn.Linear(3 * width, s, bias=False), nn.Tanh())
        self.reference = method == "explicit"

    def forward(self, h: Tensor, basis: Tensor, u: Tensor, cut: Tensor) -> Tensor:
        w = torch.tanh(
            self.edge(basis) + self.neighbor(h).unsqueeze(1)
        ) * cut.unsqueeze(-1)
        corr = explicit(w, u) if self.reference else moments(w, u)
        return h + self.mix(corr / (1.0 + cut.square().sum(2, keepdim=True)))


"""Reuse the frozen v0.7 equivariant layer definitions with a single graph build."""

from torch import nn


class Backbone(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        s = d["Cs"]
        self.cv = d["Cv"]
        self.types = nn.Embedding(len(m["species"]), s)
        self.state = nn.Linear(2, s, bias=False)
        self.graph = EquivDescriptor(
            **{
                k: d[k]
                for k in ("Cs", "Cv", "n_layers", "n_rbf", "msg_hidden", "upd_hidden")
            },
            rc=m["cutoff"],
            kmax=0,
            act="tanh",
            shared=True,
            smooth=True,
        )
        self.graph.cutoff = QuinticCutoff(m["cutoff"])
        for layer in self.graph.layers:
            layer.normalize_messages = True
        self.angle = (
            Angular(s, d["n_rbf"], self.cv, m["kernel"]) if m["angular"] else None
        )

    def forward(self, x: Tensor, ch: Tensor, state: Tensor):
        h = self.types(ch).unsqueeze(0) + self.state(state).unsqueeze(1)
        v = x.new_zeros((x.size(0), x.size(1), 3, self.cv))
        r, u, mask = self.graph._build_pairs(x)
        cut = self.graph.cutoff(r) * mask.to(x.dtype)
        basis = self.graph.rbf(r) * cut.unsqueeze(-1)
        if self.angle is not None:
            h = self.angle(h, basis, u, cut)
        for layer in self.graph.layers:
            h, v = layer(h, v, u, basis, cut)
            v = bound_vectors(v, 5.0)
        return torch.cat([h, (v.square().sum(2) + 1e-12).sqrt()], -1), v


"""Charge-linear MM descriptors with shared geometry, accumulated in tiles."""

from torch import nn


class Environment(nn.Module):
    def __init__(self, chunk):
        super().__init__()
        self.chunk = chunk
        self.cut = QuinticCutoff(4.5)

    def forward(self, x: Tensor, y: Tensor, q: Tensor, v: Tensor) -> Tensor:
        phi = torch.zeros_like(x[:, :, :1])
        local = torch.zeros_like(phi)
        field = torch.zeros_like(x)
        tensor = x.new_zeros((x.size(0), x.size(1), 3, 3))
        eye = torch.eye(3, dtype=x.dtype, device=x.device)
        for i in range(0, y.size(1), self.chunk):
            d = x.unsqueeze(2) - y[:, None, i : i + self.chunk, :]
            z = q[:, None, i : i + self.chunk]
            sq = d.square().sum(-1)
            a, b, c = coulomb_kernel(sq, 0.8)
            phi = phi + (z * a).sum(2, keepdim=True)
            local = local + (z * self.cut((sq + 1e-12).sqrt())).sum(2, keepdim=True)
            field = field + ((z * b).unsqueeze(-1) * d).sum(2)
            tensor = (
                tensor
                + (z * b).sum(2)[:, :, None, None] * eye
                - d.transpose(-1, -2) @ (d * (z * c).unsqueeze(-1))
            )
        te = (tensor @ field.unsqueeze(-1)).squeeze(-1)
        return torch.cat(
            [
                phi,
                local,
                field.square().sum(-1, keepdim=True),
                tensor.square().sum((-1, -2)).unsqueeze(-1),
                (field * te).sum(-1, keepdim=True),
                (field.unsqueeze(-1) * v).sum(2),
                (te.unsqueeze(-1) * v).sum(2),
            ],
            -1,
        )


from torch import nn


class Readout(nn.Module):
    def __init__(self, d, m, embedded):
        super().__init__()
        s, c = d["Cs"], d["Cv"]
        h = s + c
        self.feedback = m["feedback"]
        self.learned = m["charge"] == "learned"
        self.charge = (
            nn.Linear(h, 2 if self.learned else 1) if m["charge"] != "off" else None
        )
        self.intrinsic = nn.Sequential(
            nn.Linear(h + int(self.feedback), s), nn.Tanh(), nn.Linear(s, 1)
        )
        self.env = Environment(m["chunk"]) if embedded else None
        self.two = m["response"] == "difference"
        f = 5 + 2 * c
        self.inject = nn.Linear(f, h, bias=False) if embedded else None
        self.response = (
            nn.Sequential(
                nn.Linear(h + int(self.feedback), s),
                nn.Tanh(),
                nn.Linear(s, 1 if self.two else f),
            )
            if embedded
            else None
        )

    def project(self, h: Tensor, total: Tensor) -> Tensor:
        if self.charge is None:
            return torch.zeros_like(h[:, :, 0])
        a = self.charge(h)
        raw = a[:, :, 0]
        w = (
            torch.softmax(a[:, :, 1], 1)
            if self.learned
            else torch.ones_like(raw) / raw.size(1)
        )
        return raw + w * (total - raw.sum(1, keepdim=True))

    def forward(
        self, h: Tensor, v: Tensor, x: Tensor, y: Tensor, q: Tensor, state: Tensor
    ):
        z = self.project(h, state[:, :1])
        base = torch.cat([h, z.unsqueeze(-1)], -1) if self.feedback else h
        intrinsic = self.intrinsic(base).sum(1)
        delta = torch.zeros_like(intrinsic)
        if (
            self.env is not None
            and self.inject is not None
            and self.response is not None
        ):
            f = torch.tanh(self.env(x, y, q, v))
            he = h + torch.tanh(self.inject(f))
            z = self.project(he, state[:, :1])
            mixed = torch.cat([he, z.unsqueeze(-1)], -1) if self.feedback else he
            if self.two:
                delta = (self.response(mixed) - self.response(base)).sum(1)
            else:
                delta = (self.response(mixed) * f).sum(-1).sum(1, keepdim=True)
        return intrinsic, delta, z


from torch import nn


class AngularModel(nn.Module):
    def __init__(self, d, m, embedded=True):
        super().__init__()
        self.backbone = Backbone(d, m)
        self.readout = Readout(d, m, embedded)
        self.core = (
            NuclearRepulsion(
                {"trainer": {"species": m["species"]}},
                len(m["species"]),
                {"repulsion": True},
            )
            if m["core"]
            else None
        )
        self.embedded = embedded

    def forward(
        self,
        x: Tensor,
        ch: Tensor,
        y: Tensor,
        q: Tensor,
        mask: Tensor,
        state: Tensor,
        compute_mm_esp: bool = False,
    ) -> Dict[str, Tensor]:
        if compute_mm_esp:
            raise ValueError("v05 uses direct coordinate derivatives")
        if ch.dim() == 2:
            if not bool((ch == ch[:1]).all()):
                raise ValueError("Static batch needs a shared element sequence")
            ch = ch[0]
        ch = ch.long()
        x = x.requires_grad_(True)
        y = y.requires_grad_(True)
        active = mask > 0
        if not self.embedded and bool(active.any()):
            raise ValueError("An isolated model received MM input")
        h, v = self.backbone(x, ch, state)
        intrinsic, delta, z = self.readout(
            h,
            v,
            x,
            torch.where(active.unsqueeze(-1), y, torch.zeros_like(y)),
            torch.where(active, q, torch.zeros_like(q)),
            state,
        )
        energy = intrinsic + delta
        if self.core is not None:
            energy = energy + self.core(x, ch)
        grads = torch.autograd.grad(
            [energy.sum()],
            [x, y],
            create_graph=self.training,
            retain_graph=self.training,
            allow_unused=True,
        )
        gx, gy = grads[0], grads[1]
        a = gx if gx is not None else torch.zeros_like(x)
        b = gy if gy is not None else torch.zeros_like(y)
        if not bool(
            torch.isfinite(energy).all()
            and torch.isfinite(a).all()
            and torch.isfinite(b).all()
        ):
            raise ValueError("Nonfinite potential or gradient")
        out = {
            "energy": energy,
            "qm_grad": a,
            "mm_grad": b,
            "embedding_energy": delta,
            "intrinsic_energy": intrinsic,
        }
        if self.readout.charge is not None:
            out["qm_Q"] = z
        return out


def packed(model, x, ch, y, q, mask, qm_batch, mm_batch, state):
    """Group equal ordered species sequences. Gradients never cross graph boundaries."""
    groups = {}
    # A single host copy of indexing data avoids per-graph GPU synchronization.
    qm_ids = [[] for _ in range(len(state))]
    mm_ids = [[] for _ in range(len(state))]
    for labels, indices in ((qm_batch, qm_ids), (mm_batch, mm_ids)):
        for j, g in enumerate(labels.tolist()):
            if g < 0 or g >= len(state):
                raise ValueError("Batch index outside state table")
            indices[g].append(j)
    species = ch.tolist()
    for i, atoms in enumerate(qm_ids):
        if not atoms:
            raise ValueError("Empty QM graph")
        key = tuple(species[j] for j in atoms), len(mm_ids[i])
        groups.setdefault(key, []).append(i)
    columns = {}
    order = {"qm": [], "mm": [], "frame": []}
    for ids in groups.values():
        a = torch.tensor([qm_ids[i] for i in ids], device=x.device, dtype=torch.long)
        b = torch.tensor([mm_ids[i] for i in ids], device=x.device, dtype=torch.long)
        out = model(x[a], ch[a], y[b], q[b], mask[b], state[ids])
        order["qm"].append(a.flatten())
        order["mm"].append(b.flatten())
        order["frame"].append(torch.tensor(ids, device=x.device))
        for k, v in out.items():
            columns.setdefault(k, []).append(
                v.flatten(0, 1) if k.startswith(("qm_", "mm_")) else v
            )
    inverse = {k: torch.cat(v).argsort() for k, v in order.items()}
    return {
        k: torch.cat(v)[
            inverse[k.split("_")[0] if k.startswith(("qm_", "mm_")) else "frame"]
        ]
        for k, v in columns.items()
    }
