"""Core: metrics implementation."""
from __future__ import annotations

from fnmatch import fnmatch
from mlp_qmmm.a_input_types.utils import EV_TO_KCALMOL
from mlp_qmmm.core.contracts import ENERGY_NAMES, EPS_ESP, region_key
from mlp_qmmm.core.geometry import _scatter_sum
from torch import Tensor
from torch import nn
from typing import Mapping
import math
import torch


def make_loss(spec: Mapping) -> nn.Module:
    kind = str(spec.get("type", "mse")).lower()
    if kind in ("l2", "mse"):
        return nn.MSELoss(reduction="none")
    if kind in ("l1", "mae"):
        return nn.L1Loss(reduction="none")
    if kind in ("huber", "smoothl1"):
        # Preserve legacy huber = SmoothL1 semantics, not torch HuberLoss.
        beta = float(spec.get("beta", 1.))
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("SmoothL1 beta must be finite and positive")
        return nn.SmoothL1Loss(beta=beta, reduction="none")
    raise ValueError(f"Unknown loss type {kind}")


def broadcast_mask(mask: Tensor, values: Tensor) -> Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    try:
        return (mask > 0).expand_as(values)
    except RuntimeError as exc:
        raise ValueError(f"Mask {tuple(mask.shape)} cannot cover target {tuple(values.shape)}") from exc


def choose_mask(name: str, batch: dict, masks: dict, p: Tensor) -> Tensor:
    region = region_key(name)
    valid = torch.ones_like(p, dtype=torch.bool)
    if region == "mm":
        valid = valid & broadcast_mask(batch["mm_type"], p)
        if "espgrad" in name or name == "mm_esp_grad":
            valid = valid & broadcast_mask(batch["mm_Q"].abs() > EPS_ESP, p)
    match = masks.get(name)
    if match is None:
        match = next((v for k, v in masks.items() if fnmatch(name, k)), None)
    if match is not None:
        valid = valid & broadcast_mask(batch[match], p)
    return valid


def normalize_shapes(p: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    if p.shape == t.shape:
        return p, t
    if p.ndim == t.ndim+1 and p.shape[-1] == 1 and p.shape[:-1] == t.shape:
        return p.squeeze(-1), t
    if t.ndim == p.ndim+1 and t.shape[-1] == 1 and t.shape[:-1] == p.shape:
        return p, t.squeeze(-1)
    raise ValueError(f"Prediction/target shape mismatch: {tuple(p.shape)} vs {tuple(t.shape)}")


def reduce_stats(values: Tensor, mask: Tensor, *, batch: dict, region: str | None, frame_equal: bool) -> tuple[Tensor, Tensor]:
    """Return sum and count of elements, or sum and count of valid frame means."""
    safe = torch.where(mask, values, torch.zeros_like(values))
    if not frame_equal:
        return safe.sum(), mask.sum().to(values.dtype)
    if "num_graphs" in batch and region:
        # Flatten per atom, not per graph. Explicit width handles empty MM tensors.
        width = math.prod(values.shape[1:])
        sums = _scatter_sum(safe.reshape(len(values), width).sum(-1), batch[region+"_batch"], batch["num_graphs"])
        counts = _scatter_sum(mask.reshape(len(values), width).sum(-1).to(values.dtype), batch[region+"_batch"], batch["num_graphs"])
    else:
        dims = tuple(range(1, values.ndim))
        sums = safe.sum(dim=dims) if dims else safe
        counts = mask.sum(dim=dims).to(values.dtype) if dims else mask.to(values.dtype)
    valid = counts > 0
    return (sums / counts.clamp_min(1)).sum(), valid.sum().to(values.dtype)


def unit_for(key: str, units: str) -> tuple[float,str]:
    kcal = str(units).lower().startswith("kcal")
    factor, name = (EV_TO_KCALMOL, "kcal/mol") if kcal else (1., "eV")
    if "espgrad" in key or key == "mm_esp_grad":
        name += "/(e Å)"
    elif "grad" in key:
        name += "/Å"
    elif key.endswith("_esp"):
        name += "/e"
    elif key not in ENERGY_NAMES:
        return 1., "native"
    return factor, name
