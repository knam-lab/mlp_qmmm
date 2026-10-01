# mlp_qmmm/a_input_types/utils.py
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
import glob
import os
import tempfile

import numpy as np


# -----------------------------------------------------------------------------
# Shared constants / types
# -----------------------------------------------------------------------------

KCALMOL_TO_EV = 0.0433641153087705
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
EV_TO_KCALMOL = 1.0 / KCALMOL_TO_EV
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
PathLikeOrGlob = Union[str, os.PathLike]
SCI = "{:.6e}"

VALID_ENERGY_MODES = {"diff","diff_demean","diff_divmean","diff_zscore",
    "high","high_demean","low","low_demean",}

DEFAULT_GRAD_OUTLIER_KEYS = ("qm_grad_high","qm_grad_low","qm_dgrad",
    "mm_grad_high","mm_grad_low","mm_dgrad",)


# -----------------------------------------------------------------------------
# Filesystem / path helpers
# -----------------------------------------------------------------------------

def atomic_write(path: str, data: str) -> None:
    """Atomically replace a text file with *data*."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
    os.replace(tmp, path)


def expand_paths(path_or_glob: PathLikeOrGlob) -> List[str]:
    """Expand one file, directory, or glob using the historical adapter rules."""
    p = str(path_or_glob)
    if os.path.isdir(p):
        files = [
            os.path.join(p, fn)
            for fn in os.listdir(p)
            if os.path.isfile(os.path.join(p, fn))
        ]
        files.sort()
        return files
    if os.path.isfile(p):
        return [p]
    files = sorted(glob.glob(p))
    if not files:
        raise FileNotFoundError(f"No input files matched: {path_or_glob}")
    return files


def expand_input_paths(
    paths: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob],
) -> List[str]:
    """Expand one or many path specifications and return stable sorted order."""
    if isinstance(paths, (str, os.PathLike)):
        files = expand_paths(paths)
    else:
        files: List[str] = []
        for p in paths:
            files.extend(expand_paths(p))
    return sorted(files)


def common_input_dir(files: Sequence[str]) -> str:
    """Return the historical common input directory, falling back to CWD."""
    try:
        return os.path.commonpath(
            [os.path.abspath(os.path.dirname(f)) for f in files]
        )
    except ValueError:
        return os.getcwd()


# -----------------------------------------------------------------------------
# Generic text-row parsing helpers
# -----------------------------------------------------------------------------

def parse_numeric_row(line: str) -> np.ndarray:
    return np.asarray([float(t) for t in line.strip().split()], dtype=np.float64)


def expect_header(lines: List[str], i: int, prefix: str) -> None:
    if i >= len(lines) or not lines[i].startswith(prefix):
        got = lines[i][:80] if i < len(lines) else "<EOF>"
        raise ValueError(f"Expected header '{prefix}', got: {got}")


def read_tail(lines: List[str],start: int,nrows: int,keep_cols: int,) -> np.ndarray:
    out = np.empty((nrows, keep_cols), dtype=np.float64)
    i = start
    for r in range(nrows):
        row = parse_numeric_row(lines[i])
        if row.size < keep_cols:
            raise ValueError(f"Row too short at line {i}: need ≥{keep_cols}, got {row.size}")
        out[r] = row[-keep_cols:]
        i += 1
    return out


def read_first_tokens_as_int(lines: List[str],start: int,nrows: int,) -> np.ndarray:
    idxs = np.empty((nrows,), dtype=np.int32)
    i = start
    for _ in range(nrows):
        tok0 = lines[i].split()[0]
        idxs[i - start] = int(float(tok0))
        i += 1
    return idxs


# -----------------------------------------------------------------------------
# Array-shape helpers
# -----------------------------------------------------------------------------

def pad1d(a: np.ndarray,L: int,fill: float = 0.0,dtype=np.float32,) -> np.ndarray:
    out = np.full((L,), fill, dtype=dtype)
    if a.size:
        out[:a.size] = a.astype(dtype, copy=False)
    return out


def pad3(a: np.ndarray,L: int,fill: float = 0.0,dtype=np.float32,) -> np.ndarray:
    out = np.full((L, 3), fill, dtype=dtype)
    if a.size:
        out[:a.shape[0], :] = a.astype(dtype, copy=False)
    return out


# -----------------------------------------------------------------------------
# Generic filtering helpers
# -----------------------------------------------------------------------------

def tukey_keep(values: np.ndarray, k: float) -> np.ndarray:
    """Return the historical Tukey-fence keep mask."""
    q1 = float(np.nanpercentile(values, 25.0))
    q3 = float(np.nanpercentile(values, 75.0))
    iqr = max(q3 - q1, 1e-12)
    lo = q1 - k * iqr
    hi = q3 + k * iqr
    v = values.astype(np.float64, copy=False)
    return (v >= lo) & (v <= hi)


def array_range(arr: np.ndarray) -> Tuple[float, float]:
    return (float(np.nanmin(arr)) if arr.size else 0.0,
        float(np.nanmax(arr)) if arr.size else 0.0,)


def reduce_gradient_magnitudes(mags: np.ndarray, metric: str) -> float:
    """Reduce per-atom L2 magnitudes using the historical metric behavior."""
    if mags.size == 0:
        return 0.0
    if metric == "max_l2":
        return float(np.max(mags))
    if metric == "median_l2":
        return float(np.median(mags))
    # Historical behavior: any other value falls back to mean_l2.
    return float(np.mean(mags))


def frame_score_qm(arr: np.ndarray,metric: str,qm_type: Optional[np.ndarray] = None,) -> float:
    if qm_type is not None:
        mask = qm_type.astype(np.float64, copy=False) > 0.5
        if not np.any(mask):
            return 0.0
        arr = arr[mask]
    mags = np.linalg.norm(arr.astype(np.float64, copy=False),axis=1,)
    return reduce_gradient_magnitudes(mags, metric)


def frame_score_mm(arr: np.ndarray,mm_type: np.ndarray,metric: str,) -> float:
    mask = mm_type.astype(np.float64, copy=False) > 0.5
    if not np.any(mask):
        return 0.0
    mags = np.linalg.norm(arr[mask].astype(np.float64, copy=False), axis=1)
    return reduce_gradient_magnitudes(mags, metric)


def collect_gradient_scores(frames: Sequence[Dict[str, np.ndarray]],key: str,metric: str,) -> np.ndarray:
    """Collect one per-frame gradient score using canonical QM/MM array names."""
    scores = np.empty((len(frames),), dtype=np.float64)

    if key == "qm_dgrad":
        for i, f in enumerate(frames):
            scores[i] = frame_score_qm(f["qm_grad_high"] - f["qm_grad_low"], metric,f.get("qm_type"),)
    elif key in ("qm_grad_high", "qm_grad_low"):
        for i, f in enumerate(frames):
            scores[i] = frame_score_qm(f[key], metric,f.get("qm_type"),)
    elif key == "mm_dgrad":
        for i, f in enumerate(frames):
            scores[i] = frame_score_mm(f["mm_grad_high"] - f["mm_grad_low"],f["mm_type"],metric,)
    elif key in ("mm_grad_high", "mm_grad_low"):
        for i, f in enumerate(frames):
            scores[i] = frame_score_mm(f[key], f["mm_type"], metric)
    else:
        # Historical behavior for unrecognized keys: infer QM versus MM by shape.
        for i, f in enumerate(frames):
            arr = f[key]
            if (arr.ndim == 2
                and arr.shape[1] == 3
                and "mm_type" in f
                and arr.shape[0] == f["mm_type"].shape[0]):
                scores[i] = frame_score_mm(arr, f["mm_type"], metric)
            else:
                scores[i] = frame_score_qm(arr, metric)

    return scores


# -----------------------------------------------------------------------------
# Canonical energy/target helpers
# -----------------------------------------------------------------------------

def compute_energy_stats(frames: Sequence[Dict[str, np.ndarray]],) -> Dict[str, float]:
    """Compute the exact historical kept-frame energy statistics."""
    E_low_kept = np.concatenate([f["E_low"] for f in frames]).astype(np.float64, copy=False)
    E_high_kept = np.concatenate([f["E_high"] for f in frames]).astype(np.float64, copy=False)
    dE_kept = E_high_kept - E_low_kept

    E_low_mean_eV = float(E_low_kept.mean())
    E_high_mean_eV = float(E_high_kept.mean())
    dE_mean_eV = float(dE_kept.mean())
    dE_std_eV = float(dE_kept.std(ddof=0))

    return {
        "E_low_mean_eV": E_low_mean_eV,
        "E_high_mean_eV": E_high_mean_eV,
        "dE_mean_eV": dE_mean_eV,
        "dE_std_eV": dE_std_eV,
        "E_low_mean_kcal": E_low_mean_eV * EV_TO_KCALMOL,
        "E_high_mean_kcal": E_high_mean_eV * EV_TO_KCALMOL,
        "dE_mean_kcal": dE_mean_eV * EV_TO_KCALMOL,
        "dE_std_kcal": dE_std_eV * EV_TO_KCALMOL,
        "denom_divmean": max(abs(dE_mean_eV), 1e-8),
        "denom_zscore": max(dE_std_eV, 1e-8),
    }


def resolve_energy_mode(energy_mode: Optional[str],demean: bool,) -> str:
    """Resolve/validate energy mode with historical defaults and error text."""
    if energy_mode is None:
        energy_mode = "diff_demean" if demean else "diff"
    if energy_mode not in VALID_ENERGY_MODES:
        raise ValueError(f"energy_mode must be one of {sorted(VALID_ENERGY_MODES)}, "
            f"got {energy_mode}")
    return energy_mode


def add_training_targets(frames: Sequence[Dict[str, np.ndarray]],*,energy_mode: str,
                         stats: Dict[str, float],compute_deltas: bool,) -> None:
    """Add the exact historical training-target arrays in place."""
    E_high_mean_eV = stats["E_high_mean_eV"]
    E_low_mean_eV = stats["E_low_mean_eV"]
    dE_mean_eV = stats["dE_mean_eV"]
    denom_divmean = stats["denom_divmean"]
    denom_zscore = stats["denom_zscore"]

    is_diff_mode = energy_mode.startswith("diff")

    for f in frames:
        f["E_high_dm"] = (f["E_high"].astype(np.float32) - np.float32(E_high_mean_eV))
        f["E_low_dm"] = (f["E_low"].astype(np.float32) - np.float32(E_low_mean_eV))

        if energy_mode == "diff":
            y = (f["E_high"] - f["E_low"]).astype(np.float32, copy=False)
        elif energy_mode == "diff_demean":
            y = (f["E_high"].astype(np.float32) - np.float32(E_high_mean_eV)) - (f["E_low"].astype(np.float32) - np.float32(E_low_mean_eV))
        elif energy_mode == "diff_divmean":
            y = ((f["E_high"] - f["E_low"]) / np.float32(denom_divmean)).astype(np.float32, copy=False)
        elif energy_mode == "diff_zscore":
            dE_frame = (f["E_high"] - f["E_low"]).astype(np.float32, copy=False)
            y = ((dE_frame - np.float32(dE_mean_eV))/ np.float32(denom_zscore)).astype(np.float32, copy=False)
        elif energy_mode == "high":
            y = f["E_high"].astype(np.float32, copy=False)
        elif energy_mode == "high_demean":
            y = (f["E_high"].astype(np.float32)- np.float32(E_high_mean_eV)).astype(np.float32, copy=False)
        elif energy_mode == "low":
            y = f["E_low"].astype(np.float32, copy=False)
        elif energy_mode == "low_demean":
            y = (f["E_low"].astype(np.float32)- np.float32(E_low_mean_eV)).astype(np.float32, copy=False)
        else:
            raise AssertionError("unreachable")

        f["energy"] = y
        if is_diff_mode:
            f["dE"] = y

        if compute_deltas:
            f["qm_dgrad"] = (f["qm_grad_high"] - f["qm_grad_low"]).astype(np.float32, copy=False)
            f["mm_dgrad"] = (f["mm_grad_high"] - f["mm_grad_low"]).astype(np.float32, copy=False)
            f["mm_espgrad_d"] = (f["mm_espgrad_high"] - f["mm_espgrad_low"]).astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# Optional NumPy export helpers
# -----------------------------------------------------------------------------

def save_frames_numpy(frames: Sequence[Dict[str, np.ndarray]],output_dir: Union[str, os.PathLike],
    *,prefix: str = "frame",) -> List[str]:
    """Save every canonical frame as an independent compressed NPZ file.

    Every key/value currently present in each frame dictionary is written.
    The input frame dictionaries are never modified.
    """
    out_dir = os.fspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)

    written: List[str] = []
    for i, frame in enumerate(frames, start=1):
        final_path = os.path.join(out_dir, f"{prefix}_{i:06d}.npz")

        fd, tmp_path = tempfile.mkstemp(prefix=f".{prefix}_{i:06d}_",suffix=".npz",dir=out_dir,)
        os.close(fd)
        try:
            np.savez_compressed(tmp_path, **frame)
            os.replace(tmp_path, final_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
            raise

        written.append(final_path)

    return written

# -----------------------------------------------------------------------------
# Optional-target energy helpers
# -----------------------------------------------------------------------------

def compute_available_energy_stats(frames: Sequence[Dict[str, np.ndarray]],) -> Dict[str, float]:
    """Compute statistics for energy arrays available in every frame."""
    stats: Dict[str, float] = {}

    have_high = all("E_high" in f for f in frames)
    have_low = all("E_low" in f for f in frames)

    if have_high:
        e_high = np.concatenate([f["E_high"] for f in frames]).astype(np.float64, copy=False)
        mean = float(e_high.mean())
        stats["E_high_mean_eV"] = mean
        stats["E_high_mean_kcal"] = mean * EV_TO_KCALMOL

    if have_low:
        e_low = np.concatenate([f["E_low"] for f in frames]).astype(np.float64, copy=False)
        mean = float(e_low.mean())
        stats["E_low_mean_eV"] = mean
        stats["E_low_mean_kcal"] = mean * EV_TO_KCALMOL

    if have_high and have_low:
        e_high = np.concatenate([f["E_high"] for f in frames]).astype(np.float64, copy=False)
        e_low = np.concatenate([f["E_low"] for f in frames]).astype(np.float64, copy=False)
        de = e_high - e_low
        de_mean = float(de.mean())
        de_std = float(de.std(ddof=0))

        stats["dE_mean_eV"] = de_mean
        stats["dE_std_eV"] = de_std
        stats["dE_mean_kcal"] = de_mean * EV_TO_KCALMOL
        stats["dE_std_kcal"] = de_std * EV_TO_KCALMOL
        stats["denom_divmean"] = max(abs(de_mean), 1e-8)
        stats["denom_zscore"] = max(de_std, 1e-8)

    return stats


def add_available_training_targets(frames: Sequence[Dict[str, np.ndarray]],*,energy_mode: str,
                                   stats: Dict[str, float],compute_deltas: bool,) -> None:
    """Build canonical training targets when high/low labels are optional."""
    is_diff_mode = energy_mode.startswith("diff")

    for f in frames:
        if "E_high" in f and "E_high_mean_eV" in stats:
            f["E_high_dm"] = (f["E_high"].astype(np.float32)- np.float32(stats["E_high_mean_eV"]))
        if "E_low" in f and "E_low_mean_eV" in stats:
            f["E_low_dm"] = (f["E_low"].astype(np.float32) - np.float32(stats["E_low_mean_eV"]))
        if energy_mode == "diff":
            y = (f["E_high"] - f["E_low"]).astype(np.float32, copy=False)
        elif energy_mode == "diff_demean":
            y = (f["E_high"].astype(np.float32)- np.float32(stats["E_high_mean_eV"])- f["E_low"].astype(np.float32)+ np.float32(stats["E_low_mean_eV"]))
        elif energy_mode == "diff_divmean":
            y = ((f["E_high"] - f["E_low"])/ np.float32(stats["denom_divmean"])).astype(np.float32, copy=False)
        elif energy_mode == "diff_zscore":
            de = (f["E_high"] - f["E_low"]).astype(np.float32, copy=False)
            y = ((de - np.float32(stats["dE_mean_eV"]))/ np.float32(stats["denom_zscore"])).astype(np.float32, copy=False)
        elif energy_mode == "high":
            y = f["E_high"].astype(np.float32, copy=False)
        elif energy_mode == "high_demean":
            y = (f["E_high"].astype(np.float32)- np.float32(stats["E_high_mean_eV"])).astype(np.float32, copy=False)
        elif energy_mode == "low":
            y = f["E_low"].astype(np.float32, copy=False)
        elif energy_mode == "low_demean":
            y = (f["E_low"].astype(np.float32) - np.float32(stats["E_low_mean_eV"])).astype(np.float32, copy=False)
        else:
            raise AssertionError("unreachable")

        f["energy"] = y
        if is_diff_mode:
            f["dE"] = y

        if compute_deltas:
            if "qm_grad_high" in f and "qm_grad_low" in f:
                f["qm_dgrad"] = (f["qm_grad_high"] - f["qm_grad_low"]).astype(np.float32, copy=False)
            if "mm_grad_high" in f and "mm_grad_low" in f:
                f["mm_dgrad"] = (f["mm_grad_high"] - f["mm_grad_low"]).astype(np.float32, copy=False)
            if ("mm_espgrad_high" in f and "mm_espgrad_low" in f):
                f["mm_espgrad_d"] = (f["mm_espgrad_high"] - f["mm_espgrad_low"]).astype(np.float32, copy=False)

