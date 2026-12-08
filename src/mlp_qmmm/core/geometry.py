"""Core: geometry implementation."""
from __future__ import annotations

from mlp_qmmm.core.contracts import region_key
from torch import Tensor
import torch


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: (move_batch(v, device) if isinstance(v, dict) else v.to(device, non_blocking=True) if isinstance(v, Tensor) else v) for k, v in batch.items()}


def _scatter_sum(x: Tensor, idx: Tensor, size: int) -> Tensor:
    return x.new_zeros((size, *x.shape[1:])).index_add(0, idx, x)


def rotation_matrix(dtype: torch.dtype, device: torch.device) -> Tensor:
    # QR with diagonal-sign correction yields a Haar-distributed proper rotation.
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=dtype, device=device))
    q = q * torch.where(r.diag() < 0, -1., 1.)
    sign = torch.where(torch.linalg.det(q) < 0, -1., 1.)
    return q * torch.stack((torch.ones_like(sign), torch.ones_like(sign), sign))


def prepare_batch(cpu: dict, device: torch.device, *, center: bool, rotate: bool) -> dict:
    batch = move_batch(cpu, device)
    q, m = batch["qm_coords"], batch["mm_coords"]
    if center:
        if "qm_batch" in batch:
            idx, n = batch["qm_batch"], batch["num_graphs"]
            counts = _scatter_sum(q.new_ones((len(q), 1)), idx, n)
            centers = _scatter_sum(q, idx, n) / counts
            q = q - centers[idx]
            m = m - centers[batch["mm_batch"]]
        else:
            c = q.mean(dim=1, keepdim=True)
            q, m = q-c, m-c
    if rotate:
        # CPU QR avoids a small GPU synchronization/kernel chain per batch.
        R = rotation_matrix(q.dtype, torch.device("cpu")).to(device)
        q, m = q @ R, m @ R
        for k, v in batch["targets"].items():
            if region_key(k) and "grad" in k and v.ndim >= 2 and v.shape[-1] == 3:
                batch["targets"][k] = v @ R
    active = batch["mm_type"] > 0
    batch["qm_coords"] = q
    batch["mm_coords"] = torch.where(active.unsqueeze(-1), m, torch.zeros_like(m))
    batch["mm_Q"] = torch.where(active, batch["mm_Q"], torch.zeros_like(batch["mm_Q"]))
    return batch
