"""Packed, variable-size DeepPot-MM, mathematically equivalent to DeepPotMM.

No QM padding, no global all-pairs matrix, no cutoffs, and no changes to
species-specific weights, descriptor contractions, or energy/gradient heads.
Use the same zero-based species mapping and model config as the dense version.
All atoms belonging to each configuration share a batch ID in [0, num_graphs).
Batch IDs need not be sorted. Each configuration needs >=1 QM atom; MM may be empty.
MM type masks are retained, with the original convention (positive = active).
All coordinate/charge derivatives require autograd, including at evaluation time.
This implementation is eager PyTorch; GPU performance/compilation are not assumed.
"""
from __future__ import annotations
from typing import Sequence, Tuple, Dict, Optional, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def _coulomb_factor() -> float:
    # Hartree * Bohr in eV·Å units (same as before)
    return 27.2114 * 0.529177249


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


# ---------- graph layout and physics ----------

def _group_indices(batch: Tensor, num_graphs: int) -> List[Tensor]:
    order = torch.argsort(batch, stable=True)
    counts = torch.bincount(batch, minlength=num_graphs).tolist()
    return list(order.split(counts))


def _qq_edges(groups: List[Tensor]) -> Tuple[Tensor, Tensor]:
    """Directed all-pairs edges excluding self; only within each graph."""
    centers: List[Tensor] = []
    neighbors: List[Tensor] = []
    for ids in groups:
        n = ids.numel()
        # No allocation of a global (total QM atoms)^2 mask.
        i = torch.arange(n, device=ids.device).repeat_interleave(max(n - 1, 0))
        j = torch.arange(max(n - 1, 0), device=ids.device).repeat(n)
        j = j + (j >= i).long()
        centers.append(ids[i])
        neighbors.append(ids[j])
    return torch.cat(centers), torch.cat(neighbors)


def _local_environment(coords: Tensor, center: Tensor, neighbor: Tensor) -> Tuple[Tensor, Tensor]:
    rij = coords[center] - coords[neighbor]
    inv = torch.linalg.norm(rij, dim=-1).reciprocal()
    return inv, rij * inv.square().unsqueeze(-1)


def _esp_efield_masked(atom_coords: Tensor, charge_coords: Tensor, charges: Tensor,
                       real_mask_bool: Tensor, qm_groups: List[Tensor],
                       mm_groups: List[Tensor]) -> Tuple[Tensor, Tensor]:
    """Exact Coulomb sums using one rectangular block per configuration.

    Avoids explicit storage of all QM-MM edge indices; no cross-graph pairs.
    Masked sites are excluded before constructing displacement tensors.
    """
    phi_parts: List[Tensor] = []
    field_parts: List[Tensor] = []
    for qi, mi in zip(qm_groups, mm_groups):
        mi = mi[real_mask_bool[mi]]
        rij = atom_coords[qi, None, :] - charge_coords[mi][None, :, :]
        d = (rij * rij).sum(dim=-1).clamp_min(1e-24).sqrt()
        inv = d.reciprocal()
        inv3 = inv * inv * inv
        q = charges[mi]
        phi_parts.append((q[None, :] * inv).sum(dim=-1) * _coulomb_factor())
        field_parts.append((q[None, :, None] * rij * inv3[..., None]).sum(dim=1) * _coulomb_factor())
    order = torch.cat(qm_groups)
    phi = atom_coords.new_zeros((atom_coords.shape[0],)).index_copy(0, order, torch.cat(phi_parts))
    field = torch.zeros_like(atom_coords).index_copy(0, order, torch.cat(field_parts))
    return phi, field


def _scatter_sum(values: Tensor, center: Tensor, n: int) -> Tensor:
    return values.new_zeros((n,) + values.shape[1:]).index_add(0, center, values)


def _check_descriptor_config(n_types: int, neuron: Sequence[int], axis_neuron: int) -> None:
    if n_types <= 0 or not neuron or any(n <= 0 for n in neuron):
        raise ValueError("Invalid descriptor dimensions")
    if not 1 <= axis_neuron <= neuron[-1]:
        raise ValueError("axis_neuron must be between 1 and the final embedding width")


# ---------- descriptors ----------

class Feature(nn.Module):
    def __init__(self, n_types: int = 6, neuron: Sequence[int] = (25, 50, 100), axis_neuron: int = 4):
        super().__init__()
        self.n_types = int(n_types)
        self.neuron = list(neuron)
        self.axis_neuron = int(axis_neuron)

        _check_descriptor_config(self.n_types, self.neuron, self.axis_neuron)
        layers = [Dense(self.n_types * self.n_types, 1, self.neuron[0], activation=True)]
        for i in range(len(self.neuron) - 1):
            layers.append(Dense(self.n_types * self.n_types, self.neuron[i], self.neuron[i + 1], activation=True, residual=True))
        self.local_embedding = Sequential(*layers)

    def forward(self, atom_types: Tensor, center: Tensor, neighbor: Tensor,
                loc_env_r: Tensor, loc_env_a: Tensor) -> Tensor:
        n = atom_types.shape[0]
        channels = atom_types[center] * self.n_types + atom_types[neighbor]
        G, _ = self.local_embedding((loc_env_r.unsqueeze(-1), channels))
        # V = G^T A; D = V V_axis^T (exact reassociation of the dense contraction).
        V = _scatter_sum(G.unsqueeze(-1) * loc_env_a.unsqueeze(1), center, n)
        D = V @ V[:, :self.axis_neuron, :].transpose(-1, -2)
        return D.reshape(n, self.output_length)

    @property
    def output_length(self) -> int:
        return self.neuron[-1] * self.axis_neuron


class ElectrostaticPotential(nn.Module):
    def __init__(self, n_types: int = 6, neuron: Sequence[int] = (5, 10, 20), axis_neuron: int = 4):
        super().__init__()
        self.n_types = int(n_types)
        self.neuron = list(neuron)
        self.axis_neuron = int(axis_neuron)

        _check_descriptor_config(self.n_types, self.neuron, self.axis_neuron)
        esp_layers = [Dense(self.n_types, 1, self.neuron[0], bias=True, activation=True)]
        for i in range(len(self.neuron) - 1):
            esp_layers.append(Dense(self.n_types, self.neuron[i], self.neuron[i + 1], bias=True, activation=True, residual=True))
        self.esp_embedding = Sequential(*esp_layers)

        efield_layers = [Dense(self.n_types * self.n_types, 1, self.neuron[0], bias=True, activation=True)]
        for i in range(len(self.neuron) - 1):
            efield_layers.append(Dense(self.n_types * self.n_types, self.neuron[i], self.neuron[i + 1], bias=True, activation=True, residual=True))
        self.efield_embedding = Sequential(*efield_layers)

    def forward(self, atom_types: Tensor, center: Tensor, neighbor: Tensor,
                loc_env_a: Tensor, esp_scalar: Tensor, efield: Tensor) -> Tensor:
        n = atom_types.shape[0]
        esp_out, _ = self.esp_embedding((esp_scalar.unsqueeze(-1), atom_types))
        proj = (loc_env_a * efield[center]).sum(dim=-1)
        channels = atom_types[center] * self.n_types + atom_types[neighbor]
        H, _ = self.efield_embedding((proj.unsqueeze(-1), channels))
        # 2 H^T H_axis = 2 sum_j H_ij (H_ij,axis)^T.
        D = 2.0 * _scatter_sum(H.unsqueeze(-1) * H[:, :self.axis_neuron].unsqueeze(1), center, n)
        return torch.cat((esp_out, D.reshape(n, self.neuron[-1] * self.axis_neuron)), dim=-1)

    @property
    def output_length(self) -> int:
        return self.neuron[-1] * (self.axis_neuron + 1)


class Fitting(nn.Module):
    def __init__(self, n_types: int = 6, in_features: int = 0, neuron: Sequence[int] = (240, 240, 240)):
        super().__init__()
        self.n_types = int(n_types)
        self.neuron = list(neuron)

        if self.n_types <= 0 or not self.neuron or any(n <= 0 for n in self.neuron):
            raise ValueError("Invalid fitting network dimensions")
        layers = [Dense(self.n_types, in_features, self.neuron[0], activation=True)]
        for i in range(len(self.neuron) - 1):
            layers.append(Dense(self.n_types, self.neuron[i], self.neuron[i + 1], activation=True, residual=True))
        layers.append(Dense(self.n_types, self.neuron[-1], 1))
        self.fitting_net = Sequential(*layers)

    def forward(self, input: Tuple[Tensor, Tensor]) -> Tensor:
        y, _ = self.fitting_net(input)  # (N_qm_total, 1)
        return y


class DeepPotMMFlex(nn.Module):
    """Packed input interface for the future flexible trainer.

    qm_coords: (Nq,3), atom_types: (Nq,), mm_coords: (Nm,3),
    mm_Q/mm_type: (Nm,), qm_batch: (Nq,), mm_batch: (Nm,), num_graphs: int.
    Returns energy/dE (B,1) and the original gradient/ESP keys in packed
    atom order. Gradients are dE/dR, not forces. All outputs have identical
    meaning to the dense model; alias names do not represent separate heads.
    """
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg.get("model", {})
        self.validate_inputs = bool(m.get("validate_inputs", True))
        dcfg = m.get("descriptor", {})
        ecfg = m.get("esp", {})
        fcfg = m.get("fitting_net", {})

        self.descriptor = Feature(
            n_types=int(dcfg.get("n_types", 6)),
            neuron=tuple(dcfg.get("neuron", [25, 50, 100])),
            axis_neuron=int(dcfg.get("axis_neuron", 4)),
        )
        self.esp = ElectrostaticPotential(
            n_types=int(ecfg.get("n_types", 6)),
            neuron=tuple(ecfg.get("neuron", [5, 10, 20])),
            axis_neuron=int(ecfg.get("axis_neuron", 4)),
        )
        self.fitting_net = Fitting(
            n_types=int(fcfg.get("n_types", 6)),
            in_features=self.descriptor.output_length + self.esp.output_length,
            neuron=tuple(fcfg.get("neuron", [240, 240, 240])),
        )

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
        n_types = min(self.descriptor.n_types, self.esp.n_types, self.fitting_net.n_types)
        if bool(((atom_types < 0) | (atom_types >= n_types)).any()):
            raise ValueError("atom_types outside configured type index range")
        for batch in (qm_batch, mm_batch):
            if bool(((batch < 0) | (batch >= num_graphs)).any()):
                raise ValueError("Batch IDs must be in [0, num_graphs)")
        if bool((torch.bincount(qm_batch.long(), minlength=num_graphs) == 0).any()):
            raise ValueError("Every graph must contain at least one QM atom")

    def forward(self, qm_coords: Tensor, atom_types: Tensor, mm_coords: Tensor,
                mm_Q: Tensor, mm_type: Tensor, qm_batch: Tensor,
                mm_batch: Tensor, num_graphs: int) -> Dict[str, Tensor]:
        if self.validate_inputs:
            self._validate_inputs(qm_coords, atom_types, mm_coords, mm_Q, mm_type,
                                  qm_batch, mm_batch, num_graphs)
        atom_types = atom_types.long()
        qm_batch = qm_batch.long()
        mm_batch = mm_batch.long()
        # require grads on inputs (for autograd-based heads)
        qm_coords = qm_coords.requires_grad_(True)
        mm_coords = mm_coords.requires_grad_(True)
        mm_Q      = mm_Q.requires_grad_(True)

        # mask pads
        real_mask_bool = (mm_type > 0)
        mm_mask = real_mask_bool.to(mm_Q.dtype)
        q_eff   = torch.where(real_mask_bool, mm_Q, torch.zeros_like(mm_Q))

        # Construct within-graph environments once, shared by both descriptors.
        qm_groups = _group_indices(qm_batch, num_graphs)
        mm_groups = _group_indices(mm_batch, num_graphs)
        center, neighbor = _qq_edges(qm_groups)
        loc_env_r, loc_env_a = _local_environment(qm_coords, center, neighbor)
        phi, field = _esp_efield_masked(qm_coords, mm_coords, q_eff, real_mask_bool,
                                       qm_groups, mm_groups)
        desc = self.descriptor(atom_types, center, neighbor, loc_env_r, loc_env_a)
        esp = self.esp(atom_types, center, neighbor, loc_env_a, phi, field)
        feats = torch.cat((desc, esp), dim=-1)
        atom_E = self.fitting_net((feats, atom_types))
        energy = _scatter_sum(atom_E, qm_batch, num_graphs)

        # gradients of scalar energy wrt inputs
        retain = bool(self.training)
        create = bool(self.training)
        g_qm_opt, g_qeff_opt, g_R_opt = torch.autograd.grad(
            outputs=[energy.sum()],
            inputs=[qm_coords, q_eff, mm_coords],
            retain_graph=retain,
            create_graph=create,
            allow_unused=True,
        )

        # fill Nones
        g_qm   = g_qm_opt   if g_qm_opt   is not None else torch.zeros_like(qm_coords)
        g_qeff = g_qeff_opt if g_qeff_opt is not None else torch.zeros_like(q_eff)
        g_R    = g_R_opt    if g_R_opt    is not None else torch.zeros_like(mm_coords)

        # mask padded MM atoms
        mm_mask3 = mm_mask.unsqueeze(-1)
        g_R_masked = g_R * mm_mask3

        # ∂E/∂q (zero on pads)
        mm_esp = g_qeff * mm_mask

        # (∂E/∂R)/q with safe divide & mask
        valid  = real_mask_bool & (mm_Q.abs() > 0)
        safe_q = torch.where(valid, mm_Q, torch.ones_like(mm_Q))
        mm_esp_grad = (g_R / safe_q.unsqueeze(-1)) * valid.unsqueeze(-1).to(g_R.dtype)

        # emit aliases so the trainer can pick any target name
        return {
            # energy
            "energy": energy,
            "dE": energy,  # alias for legacy "dE" configs

            # QM grads
            "qm_grad": g_qm,
            "qm_grad_high": g_qm,
            "qm_grad_low": g_qm,
            "qm_dgrad": g_qm,

            # MM Cartesian energy gradients (∂E/∂R)
            "mm_grad": g_R_masked,
            "mm_grad_high": g_R_masked,
            "mm_grad_low": g_R_masked,
            "mm_dgrad": g_R_masked,

            # MM charge/ESP heads
            "mm_esp": mm_esp,                  # ∂E/∂q
            "mm_espgrad_d": mm_esp_grad,       # (∂E/∂R)/q
            "mm_espgrad_high": mm_esp_grad,    # aliases for convenience
            "mm_espgrad_low": mm_esp_grad,
        }
