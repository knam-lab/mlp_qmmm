"""Shared NumPy utilities for QM/MM input adapters.

Adapters translate their own input formats into canonical frame dictionaries.
Keep format-specific headers, column layouts and parsing rules in the adapter.
This module works on individual frames, including variable-size and padded
QM/MM regions, and does not depend on a trainer or neural-network framework.

Canonical units: energy eV, coordinates Angstrom, gradients eV/Angstrom,
charges elementary charge. Energy preprocessing uses float64 intermediates;
training targets retain the historical float32 output dtype.
"""
from __future__ import annotations

import glob
import os
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# -----------------------------------------------------------------------------
# 01. Shared constants and canonical data conventions
# -----------------------------------------------------------------------------

KCALMOL_TO_EV = 0.0433641153087705
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
EV_TO_KCALMOL = 1.0 / KCALMOL_TO_EV
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
PathLikeOrGlob = Union[str, os.PathLike]
Frame = Dict[str, np.ndarray]
SCI = "{:.6e}"

# Energy mode -> (source, reference, scale). Keep the public mode names stable.
_ENERGY_MODE_SPECS = {
    "diff": ("diff", None, None),
    "diff_demean": ("diff", "dE_mean_eV", None),
    "diff_divmean": ("diff", None, "denom_divmean"),
    "diff_zscore": ("diff", "dE_mean_eV", "denom_zscore"),
    "high": ("high", None, None),
    "high_demean": ("high", "E_high_mean_eV", None),
    "low": ("low", None, None),
    "low_demean": ("low", "E_low_mean_eV", None),
}
VALID_ENERGY_MODES = set(_ENERGY_MODE_SPECS)
ENERGY_REQUIREMENTS = {
    mode: (("E_high", "E_low") if source == "diff" else (f"E_{source}",))
    for mode, (source, _, _) in _ENERGY_MODE_SPECS.items()
}
VALID_GRADIENT_METRICS = {"mean_l2", "max_l2", "median_l2"}

# These describe known canonical fields, not a mandatory schema for all adapters.
ENERGY_KEYS = ("E_low", "E_high")
QM_STRUCTURE_KEYS = ("qm_idx", "qm_Z", "qm_Q", "qm_type", "qm_coords")
MM_STRUCTURE_KEYS = ("mm_idx", "mm_type", "mm_Q", "mm_coords")
QM_GRADIENT_KEYS = ("qm_grad_low", "qm_grad_high", "qm_dgrad")
MM_GRADIENT_KEYS = ("mm_grad_low", "mm_grad_high", "mm_dgrad")
MM_ESPGRAD_KEYS = ("mm_espgrad_low", "mm_espgrad_high", "mm_espgrad_d")
DEFAULT_GRAD_OUTLIER_KEYS = (
    "qm_grad_high", "qm_grad_low", "qm_dgrad",
    "mm_grad_high", "mm_grad_low", "mm_dgrad",
)
_DELTA_FIELDS = {
    "qm_dgrad": ("qm_grad_high", "qm_grad_low"),
    "mm_dgrad": ("mm_grad_high", "mm_grad_low"),
    "mm_espgrad_d": ("mm_espgrad_high", "mm_espgrad_low"),
}
_ENERGY_SCALE_FLOOR = 1e-8


# -----------------------------------------------------------------------------
# 02. Filesystem / path helpers (shared by all adapters)
# -----------------------------------------------------------------------------

def atomic_write(path: str, data: str) -> None:
    """Atomically replace a text file using a unique, same-directory temp file."""
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def expand_paths(path_or_glob: PathLikeOrGlob) -> List[str]:
    """Expand one file, directory or glob using the historical adapter rules.

    No extension filter is imposed here; each adapter owns its file format.
    """
    p = os.fspath(path_or_glob)
    if os.path.isdir(p):
        return sorted(os.path.join(p, fn) for fn in os.listdir(p)
                      if os.path.isfile(os.path.join(p, fn)))
    if os.path.isfile(p):
        return [p]
    files = sorted(glob.glob(p))
    if not files:
        raise FileNotFoundError(f"No input files matched: {path_or_glob}")
    return files


def expand_input_paths(paths: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob]) -> List[str]:
    """Expand one or many path specifications and return stable sorted order."""
    if isinstance(paths, (str, os.PathLike)):
        return expand_paths(paths)
    return sorted(f for path in paths for f in expand_paths(path))


def common_input_dir(files: Sequence[str]) -> str:
    """Return the common input directory, falling back to CWD."""
    try:
        return os.path.commonpath([os.path.abspath(os.path.dirname(f)) for f in files])
    except ValueError:
        return os.getcwd()


# -----------------------------------------------------------------------------
# 03. Text-format helpers (currently used by CHARMM MNDO97/MTS)
# -----------------------------------------------------------------------------
# Generic line operations only. Actual headers and column layouts belong in
# charmmndo97mts.py or the corresponding future text adapter.


def parse_numeric_row(line: str) -> np.ndarray:
    return np.asarray([float(t) for t in line.strip().split()], dtype=np.float64)


def expect_header(lines: List[str], i: int, prefix: str) -> None:
    if i < 0 or i >= len(lines) or not lines[i].startswith(prefix):
        got = lines[i][:80] if 0 <= i < len(lines) else "<EOF>"
        raise ValueError(f"Expected header '{prefix}', got: {got}")


def _check_row_bounds(lines: Sequence[str], start: int, nrows: int) -> None:
    if start < 0 or nrows < 0 or start + nrows > len(lines):
        raise ValueError(f"Invalid row range: start={start}, nrows={nrows}, available={len(lines)}")


def read_tail(lines: List[str], start: int, nrows: int, keep_cols: int) -> np.ndarray:
    _check_row_bounds(lines, start, nrows)
    if keep_cols <= 0:
        raise ValueError("keep_cols must be positive")
    out = np.empty((nrows, keep_cols), dtype=np.float64)
    for r, i in enumerate(range(start, start + nrows)):
        row = parse_numeric_row(lines[i])
        if row.size < keep_cols:
            raise ValueError(f"Row too short at line {i}: need >= {keep_cols}, got {row.size}")
        out[r] = row[-keep_cols:]
    return out


def read_first_tokens_as_int(lines: List[str], start: int, nrows: int) -> np.ndarray:
    _check_row_bounds(lines, start, nrows)
    out = np.empty(nrows, dtype=np.int32)
    limits = np.iinfo(out.dtype)
    for r, i in enumerate(range(start, start + nrows)):
        tokens = lines[i].split()
        if not tokens:
            raise ValueError(f"Missing integer token at line {i}")
        value = float(tokens[0])
        if not np.isfinite(value) or not value.is_integer() or not limits.min <= value <= limits.max:
            raise ValueError(f"Invalid int32 token at line {i}: {tokens[0]!r}")
        out[r] = int(value)
    return out


# -----------------------------------------------------------------------------
# 04. Array / shape helpers (optional padding, no dataset-wide constraints)
# -----------------------------------------------------------------------------

def _pad_array(a: np.ndarray, L: int, trailing_shape: Tuple[int, ...], fill: float, dtype) -> np.ndarray:
    a = np.asarray(a)
    # Accept the historical empty-array convention for empty MM regions.
    if a.shape == (0,) and trailing_shape:
        a = a.reshape((0,) + trailing_shape)
    if a.ndim != 1 + len(trailing_shape) or a.shape[1:] != trailing_shape:
        raise ValueError(f"Expected shape (N,){trailing_shape}, got {a.shape}")
    if L < 0 or a.shape[0] > L:
        raise ValueError(f"Cannot pad {a.shape[0]} rows to capacity {L}")
    out = np.full((L,) + trailing_shape, fill, dtype=dtype)
    out[:a.shape[0]] = a.astype(dtype, copy=False)
    return out


def pad1d(a: np.ndarray, L: int, fill: float = 0.0, dtype=np.float32) -> np.ndarray:
    return _pad_array(a, L, (), fill, dtype)


def pad3(a: np.ndarray, L: int, fill: float = 0.0, dtype=np.float32) -> np.ndarray:
    return _pad_array(a, L, (3,), fill, dtype)


# -----------------------------------------------------------------------------
# 05. Canonical frame validation (opt-in, adapter-independent)
# -----------------------------------------------------------------------------

def _energy_array(frame: Frame, key: str) -> np.ndarray:
    """Read one finite scalar energy, represented canonically as shape (1,)."""
    arr = np.asarray(frame[key], dtype=np.float64)
    if arr.size != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{key} must contain exactly one finite energy; got shape {arr.shape}")
    return arr.reshape(1)


def _mask_array(mask: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Atom mask must be finite with shape ({n},), got {arr.shape}")
    return arr > 0.5


def validate_frame(frame: Frame, *, energy_mode: Optional[str] = None,
                   require_gradients: bool = False) -> None:
    """Check a canonical frame without requiring identical sizes across frames.

    Coordinates are required for both regions (empty MM: shape (0, 3)). Other
    fields are checked when present. MM masks may exclude real zero-charge
    sites; consequently N_mm need not equal the number of active MM sites.
    The function is opt-in so existing adapters keep their current policy.
    """
    if energy_mode is not None:
        mode = resolve_energy_mode(energy_mode, False)
        for key in ENERGY_REQUIREMENTS[mode]:
            if key not in frame:
                raise ValueError(f"Missing {key} for energy_mode={mode!r}")
    for key in ENERGY_KEYS:
        if key in frame:
            _energy_array(frame, key)

    for region in ("qm", "mm"):
        coord_key = f"{region}_coords"
        if coord_key not in frame:
            raise ValueError(f"Missing {coord_key}")
        coords = np.asarray(frame[coord_key])
        if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
            raise ValueError(f"{coord_key} must be finite with shape (N, 3)")
        n = coords.shape[0]
        mask_key = f"{region}_type"
        mask = _mask_array(frame[mask_key], n) if mask_key in frame else None
        count_key = f"N_{region}"
        if count_key in frame:
            count = np.asarray(frame[count_key])
            if count.size != 1:
                raise ValueError(f"{count_key} must be scalar")
            value = float(count.item())
            if not np.isfinite(value) or not value.is_integer() or not 0 <= value <= n:
                raise ValueError(f"{count_key}={value} is inconsistent with {n} stored atoms")
            if mask is None and int(value) != n:
                raise ValueError(f"{count_key} differs from stored size but {mask_key} is absent")
            if mask is not None:
                active = int(mask.sum())
                if (region == "qm" and active != int(value)) or (region == "mm" and active > int(value)):
                    raise ValueError(f"{count_key} is inconsistent with {mask_key}")
        for key in (f"{region}_idx", f"{region}_Q", *(("qm_Z",) if region == "qm" else ())):
            if key in frame:
                arr = np.asarray(frame[key])
                if arr.shape != (n,) or not np.all(np.isfinite(arr)):
                    raise ValueError(f"{key} must be finite with shape ({n},)")
                if key == "qm_Z":
                    real = arr if mask is None else arr[mask]
                    if np.any((real < 1) | (real > 118) | (real != np.floor(real))):
                        raise ValueError("Real QM atoms must have integer atomic numbers in [1, 118]")
        keys = QM_GRADIENT_KEYS if region == "qm" else MM_GRADIENT_KEYS + MM_ESPGRAD_KEYS
        for key in keys:
            if key in frame:
                arr = np.asarray(frame[key])
                if arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
                    raise ValueError(f"{key} must be finite with shape ({n}, 3)")
        if require_gradients and n:
            levels = (("high", "low") if energy_mode is None or energy_mode.startswith("diff")
                      else (energy_mode.split("_")[0],))
            for level in levels:
                if f"{region}_grad_{level}" not in frame:
                    raise ValueError(f"Missing {region}_grad_{level}")


# -----------------------------------------------------------------------------
# 06. Outlier / array statistics helpers
# -----------------------------------------------------------------------------

def tukey_keep(values: np.ndarray, k: float) -> np.ndarray:
    """Tukey fence; nonfinite values are rejected, empty input gives empty mask."""
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(k) or k < 0:
        raise ValueError("Tukey fence k must be finite and nonnegative")
    finite = np.isfinite(v)
    if not np.any(finite):
        return np.zeros(v.shape, dtype=bool)
    q1, q3 = np.percentile(v[finite], [25.0, 75.0])
    iqr = max(float(q3 - q1), 1e-12)
    return finite & (v >= q1 - k * iqr) & (v <= q3 + k * iqr)


def array_range(arr: np.ndarray) -> Tuple[float, float]:
    """Return nan-aware bounds; retain (0, 0) for an empty array."""
    arr = np.asarray(arr)
    if not arr.size:
        return 0.0, 0.0
    if np.all(np.isnan(arr)):
        return float("nan"), float("nan")
    return float(np.nanmin(arr)), float(np.nanmax(arr))


# -----------------------------------------------------------------------------
# 07. Gradient helpers (shared implementation for QM and MM)
# -----------------------------------------------------------------------------

def _validate_metric(metric: str) -> None:
    if metric not in VALID_GRADIENT_METRICS:
        raise ValueError(f"Unknown gradient metric {metric!r}; expected {sorted(VALID_GRADIENT_METRICS)}")


def reduce_gradient_magnitudes(mags: np.ndarray, metric: str) -> float:
    """Reduce per-atom L2 magnitudes using the requested metric."""
    _validate_metric(metric)
    mags = np.asarray(mags)
    if not mags.size:
        return 0.0
    if metric == "max_l2":
        return float(np.max(mags))
    if metric == "median_l2":
        return float(np.median(mags))
    return float(np.mean(mags))


def frame_gradient_score(arr: np.ndarray, metric: str = "mean_l2",
                         mask: Optional[np.ndarray] = None) -> float:
    """Score one region, padded or unpadded, from per-atom gradient norms."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape == (0,):
        arr = arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected gradient shape (N, 3), got {arr.shape}")
    if mask is not None:
        arr = arr[_mask_array(mask, arr.shape[0])]
    return reduce_gradient_magnitudes(np.linalg.norm(arr, axis=1), metric)


def _difference(high: np.ndarray, low: np.ndarray, *, key: str) -> np.ndarray:
    """Subtract corresponding labels without accidental NumPy broadcasting."""
    high, low = np.asarray(high), np.asarray(low)
    if high.shape != low.shape:
        raise ValueError(f"Incompatible high/low shapes for {key}: {high.shape} and {low.shape}")
    return high.astype(np.float64) - low.astype(np.float64)


def collect_gradient_scores(frames: Sequence[Frame], key: str, metric: str) -> np.ndarray:
    """Collect per-frame scores using explicit QM/MM key prefixes, never shape inference.

    Delta scores use raw high/low arrays when both exist, as filtering may occur
    before derived targets are constructed. Otherwise use a stored delta if present.
    """
    _validate_metric(metric)
    if key.startswith("qm_"):
        mask_key = "qm_type"
    elif key.startswith("mm_"):
        mask_key = "mm_type"
    else:
        raise ValueError(f"Gradient key must have a qm_ or mm_ prefix: {key!r}")
    scores = np.empty(len(frames), dtype=np.float64)
    for i, frame in enumerate(frames):
        pair = _DELTA_FIELDS.get(key)
        if pair is not None and all(k in frame for k in pair):
            arr = _difference(frame[pair[0]], frame[pair[1]], key=key)
        else:
            arr = frame[key]
        scores[i] = frame_gradient_score(arr, metric, frame.get(mask_key))
    return scores


# -----------------------------------------------------------------------------
# 08. Energy modes, statistics, referencing and training targets
# -----------------------------------------------------------------------------

def resolve_energy_mode(energy_mode: Optional[str], demean: bool) -> str:
    """Resolve the historical default and validate the public energy mode."""
    if energy_mode is None:
        energy_mode = "diff_demean" if demean else "diff"
    if energy_mode not in VALID_ENERGY_MODES:
        raise ValueError(f"energy_mode must be one of {sorted(VALID_ENERGY_MODES)}, got {energy_mode}")
    return energy_mode


def compute_energy_stats(frames: Sequence[Frame]) -> Dict[str, float]:
    """Compute global energy statistics for labels available in every frame.

    Fit on whichever reference set the caller selects; the trainer can pass
    training-only statistics to add_training_targets for validation/test frames.
    No atom-count or composition-dependent energy referencing is imposed here.
    """
    if len(frames) == 0:
        raise ValueError("Cannot compute energy statistics for an empty dataset")
    stats: Dict[str, float] = {}
    arrays = {}
    for key in ENERGY_KEYS:
        if all(key in f for f in frames):
            values = np.concatenate([_energy_array(f, key) for f in frames])
            arrays[key] = values
            mean = float(values.mean())
            stats[f"{key}_mean_eV"] = mean
            stats[f"{key}_mean_kcal"] = mean * EV_TO_KCALMOL
    if all(key in arrays for key in ENERGY_KEYS):
        de = arrays["E_high"] - arrays["E_low"]
        mean, std = float(de.mean()), float(de.std(ddof=0))
        stats.update({
            "dE_mean_eV": mean,
            "dE_std_eV": std,
            "dE_mean_kcal": mean * EV_TO_KCALMOL,
            "dE_std_kcal": std * EV_TO_KCALMOL,
            "denom_divmean": max(abs(mean), _ENERGY_SCALE_FLOOR),
            "denom_zscore": max(std, _ENERGY_SCALE_FLOOR),
        })
    return stats


def _energy_transform_parameters(mode: str, stats: Dict[str, float]) -> Tuple[float, float]:
    _, ref_key, scale_key = _ENERGY_MODE_SPECS[mode]
    reference = float(stats[ref_key]) if ref_key is not None else 0.0
    scale = float(stats[scale_key]) if scale_key is not None else 1.0
    if not np.isfinite(reference) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid energy reference/scale for {mode}: {reference}, {scale}")
    return reference, scale


def add_training_targets(frames: Sequence[Frame], *, energy_mode: str,
                         stats: Dict[str, float], compute_deltas: bool) -> None:
    """Construct training targets in place with optional high/low labels.

    Energy target = (raw energy - reference) / scale. All energy arithmetic
    uses float64 before casting the final target to float32. The historical
    dE key remains an alias for the selected diff-mode training target.

    Gradient targets deliberately remain in physical units (eV/Angstrom),
    exactly as in the existing interface. A trainer differentiating normalized
    energy must account for the energy scale. ESP gradients retain their
    original physical units. This function does not fit statistics itself.
    """
    mode = resolve_energy_mode(energy_mode, False)
    source, _, _ = _ENERGY_MODE_SPECS[mode]
    reference, scale = _energy_transform_parameters(mode, stats)
    # Validate required energy labels before changing any frame.
    for i, frame in enumerate(frames):
        for key in ENERGY_REQUIREMENTS[mode]:
            if key not in frame:
                raise ValueError(f"Frame {i}: missing {key} for energy_mode={mode!r}")
            _energy_array(frame, key)
    for frame in frames:
        for key in ENERGY_KEYS:
            stat_key = f"{key}_mean_eV"
            if key in frame and stat_key in stats:
                frame[f"{key}_dm"] = (_energy_array(frame, key) - float(stats[stat_key])).astype(np.float32)
        if source == "diff":
            raw = _energy_array(frame, "E_high") - _energy_array(frame, "E_low")
        else:
            raw = _energy_array(frame, f"E_{source}")
        y = ((raw - reference) / scale).astype(np.float32)
        frame["energy"] = y
        if source == "diff":
            frame["dE"] = y
        if compute_deltas:
            for key, (high, low) in _DELTA_FIELDS.items():
                if high in frame and low in frame:
                    frame[key] = _difference(frame[high], frame[low], key=key).astype(np.float32)


# -----------------------------------------------------------------------------
# 09. NumPy serialization (shared export, not NumPy input-parser-specific)
# -----------------------------------------------------------------------------

def save_frames_numpy(frames: Sequence[Frame], output_dir: Union[str, os.PathLike],
                      *, prefix: str = "frame") -> List[str]:
    """Save each canonical frame as its own compressed NPZ without stacking."""
    out_dir = os.fspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    written: List[str] = []
    for i, frame in enumerate(frames, start=1):
        final_path = os.path.join(out_dir, f"{prefix}_{i:06d}.npz")
        fd, tmp_path = tempfile.mkstemp(prefix=f".{prefix}_{i:06d}_", suffix=".npz", dir=out_dir)
        os.close(fd)
        try:
            np.savez_compressed(tmp_path, **frame)
            os.replace(tmp_path, final_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        written.append(final_path)
    return written


# -----------------------------------------------------------------------------
# 10. Backward-compatible names (existing adapters need no import changes)
# -----------------------------------------------------------------------------

compute_available_energy_stats = compute_energy_stats
add_available_training_targets = add_training_targets


def frame_score_qm(arr: np.ndarray, metric: str, qm_type: Optional[np.ndarray] = None) -> float:
    return frame_gradient_score(arr, metric, qm_type)


def frame_score_mm(arr: np.ndarray, mm_type: np.ndarray, metric: str) -> float:
    return frame_gradient_score(arr, metric, mm_type)
