"""Core: data implementation."""
from __future__ import annotations

from mlp_qmmm.core.contracts import ENERGY_NAMES, STATIC_INPUTS, region_key, target_key
from mlp_qmmm.core.metrics import choose_mask
from torch import Tensor
from torch.utils.data import Dataset
from typing import Sequence
import numpy as np
import torch


def infer_species(frames: Sequence[dict], configured: Sequence[int] | None) -> list[int]:
    observed = set()
    for f in frames:
        z = np.asarray(f["qm_Z"])
        if z.ndim != 1 or np.any(z <= 0) or not np.all(z == np.floor(z)):
            raise ValueError("QM atomic numbers must be positive integers after removing padding")
        observed.update(map(int, z))
    order = sorted(observed) if configured is None else list(configured)
    if not order or len(set(order)) != len(order) or any(int(z) != z or z <= 0 for z in order):
        raise ValueError("trainer.species must contain unique positive atomic numbers")
    if observed - set(order):
        raise ValueError(f"Missing species in trainer.species: {sorted(observed - set(order))}")
    return [int(z) for z in order]


def configure_species(cfg: dict, species: list[int]) -> None:
    """Retain explicit capacity (including unused channels) for old checkpoints."""
    m = cfg["model"]
    sections = [m.setdefault(k, {}) for k in ("descriptor", "esp", "fitting_net")]
    explicit = [int(x["n_types"]) for x in [m, *sections] if "n_types" in x]
    if explicit and any(n != explicit[0] for n in explicit):
        raise ValueError("All explicit n_types settings must agree")
    n_types = explicit[0] if explicit else (len(species) if m.get("architecture","").startswith(("egnn_v04","eie-egnn-v04")) else max(6, len(species)))
    if n_types < len(species):
        raise ValueError(f"n_types={n_types} cannot accommodate {len(species)} species")
    for x in [m, *sections]:
        x["n_types"] = n_types
    cfg["trainer"]["species"] = species


def _count(frame: dict, region: str, length: int) -> int:
    key = "N_" + region
    raw = np.asarray(frame.get(key, [length]))
    if raw.size != 1 or not np.isfinite(raw).all():
        raise ValueError(f"Invalid {key}")
    value = float(raw.reshape(-1)[0])
    n = int(value)
    if n != value or n < (1 if region == "qm" else 0) or n > length:
        raise ValueError(f"Invalid {key}={value} for array length {length}")
    return n


def canonical_frame(frame: dict, flex: bool) -> dict:
    """Strip trailing padding for packed batches; retain physical masked MM sites."""
    f = dict(frame)
    if "mm_Q" not in f and "mm_charges" in f:
        f["mm_Q"] = f["mm_charges"]
    f.pop("mm_charges", None)
    for region in ("qm", "mm"):
        coords = np.asarray(f[region + "_coords"])
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"{region}_coords must have shape (N,3)")
        length = len(coords)
        n = _count(f, region, length)
        mask_key = region + "_type"
        mask = np.asarray(f.get(mask_key, np.arange(length) < n))
        if mask.shape != (length,) or not np.isfinite(mask).all() or np.any(mask[n:] != 0):
            raise ValueError(f"Invalid {mask_key} or active atoms beyond N_{region}")
        if region == "qm" and np.any(mask[:n] <= 0):
            raise ValueError("QM sites must be active; only trailing QM padding is supported")
        if region == "qm" and not flex and n != length:
            raise ValueError("Static trainer does not support QM padding; use flexible trainer")
        f[mask_key] = (mask > 0).astype(np.float32)
        f["N_" + region] = np.asarray([n], dtype=np.int32)
        stop = n if flex else length
        for k in list(f):
            if region_key(k) != region:
                continue
            v = np.asarray(f[k])
            if v.ndim < 1 or v.shape[0] != length:
                raise ValueError(f"{k} does not align with {region}_coords: {v.shape}")
            f[k] = v[:stop]
        active = f[mask_key] > 0
        if not np.isfinite(f[region + "_coords"][active]).all():
            raise ValueError(f"Nonfinite active {region} coordinates")
        if region == "mm":
            q = np.asarray(f["mm_Q"])
            if q.shape != (stop,) or not np.isfinite(q[active]).all():
                raise ValueError("Invalid active MM charges")
    if np.asarray(f["qm_Z"]).shape != (len(f["qm_coords"]),):
        raise ValueError("qm_Z must align with QM coordinates")
    return f


def to_tensor(x: np.ndarray) -> Tensor:
    arr = np.asarray(x)
    if arr.dtype.kind in "iu":
        arr = arr.astype(np.int64, copy=False)
    elif arr.dtype.kind == "f":
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype.kind != "b":
        raise ValueError(f"Unsupported training dtype: {arr.dtype}")
    return torch.from_numpy(np.ascontiguousarray(arr if arr.ndim else arr.reshape(1)))


class LazyFrameDataset(Dataset):
    """Convert only the requested frame; disk-backed canonical data stay on disk."""
    def __init__(self, frames, species, cfg, flex):
        self.frames, self.species, self.cfg, self.flex = frames, species, cfg, flex
        self.cache = {} if frames.backend=="memory" else None
    def __len__(self): return len(self.frames)
    def __getitem__(self, i):
        if self.cache is not None and i in self.cache: return self.cache[i]
        sample=FrameDataset([self.frames[i]], self.species, self.cfg, self.flex)[0]
        if self.cache is not None: self.cache[i]=sample
        return sample
    def size(self, i):
        m=self.frames.metadata[i]; return m["nq"],m["nm"]


class FrameDataset(Dataset):
    def __init__(self, frames: list[dict], species: list[int], cfg: dict, flex: bool):
        self.frames = frames
        self.species_order = species
        self.z2idx = {z: i for i, z in enumerate(species)}
        self.flex = flex
        self.samples: list[dict] = []
        self.loss_names = list(cfg["losses"])
        self.mode = cfg["adapter_kwargs"]["energy_mode"]
        inputs = set(cfg["model"]["inputs"]) - {"qm_batch", "mm_batch", "num_graphs"}
        mask_fields = set(cfg["masks"].values())
        for i, f in enumerate(frames):
            z = np.asarray(f["qm_Z"])
            f["atom_types"] = np.asarray([self.z2idx[int(v)] for v in z], dtype=np.int64)
            if not flex and i and not np.array_equal(z, frames[0]["qm_Z"]):
                raise ValueError("Static training requires identical QM species ordering in every frame; use flexible trainer")
            # Include only model inputs, explicit masks and core geometry in batches.
            needed = inputs | mask_fields | set(STATIC_INPUTS)
            sample = {}
            for k in needed:
                if k not in f:
                    raise KeyError(f"Frame {i}: missing model input/mask {k!r}")
                sample[k] = to_tensor(f[k])
            targets = {}
            for name in self.loss_names:
                k = target_key(name, self.mode)
                if k not in f:
                    raise KeyError(f"Frame {i}: loss {name!r} requires target {k!r}")
                target = to_tensor(f[k]).float()
                if name in ENERGY_NAMES and target.numel() != 1:
                    raise ValueError(f"Frame {i}: energy target must be scalar")
                region = region_key(name)
                if region and "grad" in name:
                    if target.shape != (len(f[region + "_coords"]), 3):
                        raise ValueError(f"Frame {i}: invalid Cartesian gradient shape for {name}: {target.shape}")
                if region == "mm" and name == "mm_esp" and target.shape != sample["mm_Q"].shape:
                    raise ValueError(f"Frame {i}: mm_esp target shape mismatch")
                mask = choose_mask(name, sample, cfg["masks"], target)
                if not torch.isfinite(target[mask]).all():
                    raise ValueError(f"Frame {i}: nonfinite active target {name!r}")
                targets[name] = target
            sample["targets"] = targets
            self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def _pad_first(v: Tensor, n: int) -> Tensor:
    if v.shape[0] == n:
        return v
    return torch.cat((v, v.new_zeros((n-v.shape[0], *v.shape[1:]))), dim=0)


def collate_static(samples: list[dict]) -> dict:
    """Stack homogeneous QM arrays, pad MM to maximum length in this batch."""
    n_mm = max(len(s["mm_Q"]) for s in samples)
    def stack(key, values):
        if region_key(key) == "mm":
            values = [_pad_first(v, n_mm) for v in values]
        return torch.stack(values)
    out = {k: stack(k, [s[k] for s in samples]) for k in samples[0] if k != "targets"}
    out["targets"] = {k: stack(k, [s["targets"][k] for s in samples]) for k in samples[0]["targets"]}
    return out


def collate_flex(samples: list[dict]) -> dict:
    """Pack only actual QM/MM sites, preserving each configuration's ordering."""
    def combine(k, values):
        return torch.cat(values, dim=0) if region_key(k) else torch.stack(values)
    out = {k: combine(k, [s[k] for s in samples]) for k in samples[0] if k != "targets"}
    out["targets"] = {k: combine(k, [s["targets"][k] for s in samples]) for k in samples[0]["targets"]}
    for region in ("qm", "mm"):
        counts = torch.tensor([len(s[region + "_coords"]) for s in samples], dtype=torch.long)
        out[region + "_batch"] = torch.repeat_interleave(torch.arange(len(samples)), counts)
    out["num_graphs"] = len(samples)
    return out
