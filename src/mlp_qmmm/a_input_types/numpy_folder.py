"""Adapter for frame-wise NumPy (.npz) input.

## READS

Per frame:
E_low, E_high, N_qm, N_mm, qm_idx, qm_Z, qm_Q, qm_coords,
qm_grad_low, qm_grad_high, mm_idx, mm_type, mm_Q, mm_coords,
mm_grad_low, mm_grad_high
__file__

qm_type: is read or assigned only when flex=True.

## UNITS: Input -> mlp_qmmm

Independent raw input units (any combination):
energy_unit:     ev | kcal/mol | hartree
gradient_unit:  ev/angstrom | ev/bohr | kcal/mol/angstrom | kcal/mol/bohr
                 | hartree/angstrom | hartree/bohr
coordinate_unit: angstrom | bohr
Output: eV, eV/angstrom, angstrom; charges unchanged (e).
Legacy input_units presets remain supported; explicit units override each
corresponding preset value. With no settings, inputs are already in engine units.

## DERIVED

mm_espgrad_low/high = mm_grad_low/high / mm_Q when available
energy              from required energy_mode
dE                  for diff* modes
qm_dgrad             when both QM levels are available
mm_dgrad             when both MM levels are available
mm_espgrad_d         when both MM ESP-gradient levels are available

## OPTIONS / DEFAULTS

energy_mode = REQUIRED
diff | diff_demean | diff_divmean | diff_zscore
high | high_demean | low | low_demean

flex = False
max_qm = 500       used only when flex=True; None disables QM padding
max_mm = 5000      None defers MM padding to collation

input_units = "ev"  # legacy fallback
energy_unit = None      # override legacy energy unit
gradient_unit = None    # override legacy derivative unit
coordinate_unit = None  # override legacy coordinate unit

input_gradient_type = "gradient"
gradient | force (raw QM/MM, high/low labels; internal output is always gradient)

workers = 1
mp_chunk = 4
compute_deltas = True

energy_outlier = True
energy_outlier_fence_k = 3.5
de_outlier = False
de_outlier_fence_k = 3.5

grad_outlier = False
grad_outlier_fence_k = 3.5
grad_outlier_keys = None
grad_outlier_metric = "mean_l2"
mean_l2 | max_l2 | median_l2

mm_charge_zero_eps = 0.0

write_summary = True
summary_json_path = None
summary_txt_path = None

save_numpy = False
numpy_save_dir = None
exit_after_parse = False

verbose = False
progress_every = 50

## Notes

* path may be a glob, a sequence, or a folder of .npz files.
* MM uses the MNDO-style representation; max_mm=None defers padding to collation.
* N_mm may vary between frames; N_mm=0 gives zero MM arrays with mm_type=0.
* flex enables heterogeneous QM sizes; padding is independently configurable.
* flex=False keeps QM unpadded and requires a consistent QM shape.
* flex=True returns qm_type and optionally pads QM to max_qm.
* Input padding must be trailing. Supply N_mm when mm_type masks real sites.
* N_mm includes physical sites even when zero-charge sites are masked.
* Energy filtering/statistics are global; consider disabling energy_outlier for mixed compositions.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from mlp_qmmm.a_parser import register_adapter
from mlp_qmmm.a_input_types.utils import (
    DEFAULT_GRAD_OUTLIER_KEYS,
    ENERGY_REQUIREMENTS,
    compute_energy_stats,
    add_training_targets,
    HARTREE_TO_EV,
    KCALMOL_TO_EV,
    BOHR_TO_ANGSTROM,
    PathLikeOrGlob,
    VALID_ENERGY_MODES,
    array_range,
    atomic_write,
    collect_gradient_scores,
    common_input_dir,
    expand_input_paths,
    pad1d,
    pad3,
    save_frames_numpy,
    tukey_keep,
)


# -----------------------------------------------------------------------------
# NumPy input schema coming from .npz files
# -----------------------------------------------------------------------------

PROVENANCE = ("window_id","trajectory_id","frame_id","md_step","time_ps","source_method","model_id","formal_charge","multiplicity","system_id")
NUMPY_INPUT_KEYS = PROVENANCE + (
    "E_low", "E_high", "N_qm", "N_mm",
    "qm_idx", "qm_Z", "qm_Q", "qm_type", "qm_coords",
    "qm_grad_low", "qm_grad_high",
    "mm_idx", "mm_type", "mm_Q", "mm_coords",
    "mm_grad_low", "mm_grad_high", "mm_esp",
)


# -----------------------------------------------------------------------------
# NumPy loading / normalization
# -----------------------------------------------------------------------------

def _expand_numpy_paths(paths: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob],) -> List[str]:
    files = expand_input_paths(paths)
    files = [f for f in files if str(f).lower().endswith(".npz")]
    if not files:
        raise FileNotFoundError(f"No .npz input files matched: {paths}")
    return sorted(files)


def _load_numpy_frame(path: Union[str, os.PathLike]) -> Dict[str, np.ndarray]:
    fp = os.fspath(path)
    with np.load(fp, allow_pickle=False) as data:
        frame = {
            key: np.asarray(data[key])
            for key in NUMPY_INPUT_KEYS
            if key in data.files
        }
    frame["__file__"] = np.asarray([fp], dtype=str)
    return frame


def _scalar_count(value: np.ndarray, key: str) -> int:
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"{key} must contain exactly one value; got shape {arr.shape}")
    v = float(arr.item())
    if not np.isfinite(v) or not v.is_integer() or not 0 <= v <= np.iinfo(np.int32).max:
        raise ValueError(f"{key} must be a nonnegative integer; got {v}")
    return int(v)


def _infer_region_count(frame: Dict[str, np.ndarray],region: str,) -> int:
    nkey = "N_qm" if region == "qm" else "N_mm"
    type_key = "qm_type" if region == "qm" else "mm_type"

    if nkey in frame:
        return _scalar_count(frame[nkey], nkey)

    if type_key in frame:
        arr = np.asarray(frame[type_key])
        if arr.ndim != 1:
            raise ValueError(f"{type_key} must have shape (N,), got {arr.shape}")
        active = arr.astype(np.float64) > 0.5
        n = int(active.sum())
        if not np.array_equal(active, np.arange(arr.size) < n):
            raise ValueError(f"{type_key} is not a contiguous prefix; provide {nkey} "
                             "(and use trailing padding for QM)")
        return n

    candidates = (("qm_coords", "qm_Z", "qm_idx", "qm_Q","qm_grad_high", "qm_grad_low")
        if region == "qm"
        else
        ("mm_coords", "mm_idx", "mm_Q","mm_grad_high", "mm_grad_low"))

    for key in candidates:
        if key in frame:
            arr = np.asarray(frame[key])
            if arr.ndim > 0:
                return int(arr.shape[0])

    if region == "mm":
        return 0

    raise ValueError("Cannot determine N_qm: provide N_qm or a QM array")


def _normalize_scalar_energy(frame: Dict[str, np.ndarray],key: str,factor: float,) -> None:
    if key not in frame:
        return

    arr = np.asarray(frame[key])
    if arr.size != 1:
        raise ValueError(f"{key} must contain exactly one value per frame; got {arr.shape}")

    frame[key] = np.asarray([float(arr.reshape(-1)[0]) * factor],dtype=np.float64,)


_ENERGY_FACTORS = {"ev": 1.0, "kcal/mol": KCALMOL_TO_EV, "hartree": HARTREE_TO_EV}
_COORD_FACTORS = {"angstrom": 1.0, "bohr": BOHR_TO_ANGSTROM}
_GRAD_FACTORS = {f"{e}/{r}": ef / rf for e, ef in _ENERGY_FACTORS.items()
                 for r, rf in _COORD_FACTORS.items()}
_LEGACY_UNITS = {
    "ev": ("ev", "ev/angstrom", "angstrom"),
    "kcalmol": ("kcal/mol", "kcal/mol/angstrom", "angstrom"),
    "hartreeA": ("hartree", "hartree/angstrom", "angstrom"),
    "hartreeB": ("hartree", "hartree/bohr", "bohr"),
}


def resolve_input_units(input_units: str = "ev", *,
                        energy_unit: Optional[str] = None,
                        gradient_unit: Optional[str] = None,
                        coordinate_unit: Optional[str] = None,
                        input_gradient_type: str = "gradient") -> Dict[str, str]:
    """Resolve each raw unit independently; explicit values override legacy presets."""
    if input_units not in _LEGACY_UNITS:
        raise ValueError(f"input_units must be one of {list(_LEGACY_UNITS)}, got {input_units!r}")
    units = {}
    for key, explicit, fallback, choices in zip(
        ("energy_unit", "gradient_unit", "coordinate_unit"),
        (energy_unit, gradient_unit, coordinate_unit),
        _LEGACY_UNITS[input_units],
        (_ENERGY_FACTORS, _GRAD_FACTORS, _COORD_FACTORS),
    ):
        value = fallback if explicit is None else explicit
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"{key} must be one of {list(choices)}, got {value!r}")
        units[key] = value
    if input_gradient_type not in ("gradient", "force"):
        raise ValueError("input_gradient_type must be 'gradient' or 'force'")
    units["input_gradient_type"] = input_gradient_type
    return units


def _unit_factors(units):
    return (_ENERGY_FACTORS[units["energy_unit"]],
            _GRAD_FACTORS[units["gradient_unit"]] * (-1.0 if units["input_gradient_type"] == "force" else 1.0),
            _COORD_FACTORS[units["coordinate_unit"]])


def _normalize_frame(frame: Dict[str, np.ndarray], *, input_units: str = "ev",
                     energy_unit: Optional[str] = None,
                     gradient_unit: Optional[str] = None,
                     coordinate_unit: Optional[str] = None,
                     input_gradient_type: str = "gradient") -> Dict[str, np.ndarray]:
    units = resolve_input_units(input_units, energy_unit=energy_unit,
                                gradient_unit=gradient_unit, coordinate_unit=coordinate_unit,
                                input_gradient_type=input_gradient_type)
    factor, ffactor, coord_factor = _unit_factors(units)
    out = dict(frame)

    _normalize_scalar_energy(out, "E_low", factor)
    _normalize_scalar_energy(out, "E_high", factor)

    if "mm_esp" in out:
        # Raw scalar ESP uses the energy unit per elementary charge.
        out["mm_esp"] = (np.asarray(out["mm_esp"], dtype=np.float64) * factor).astype(np.float32)
    for key in ("N_qm", "N_mm"):
        if key in out:
            out[key] = np.asarray([_scalar_count(out[key], key)],dtype=np.int32,)

    for key in ("qm_idx", "qm_Z", "mm_idx"):
        if key in out:
            arr = np.asarray(out[key], dtype=np.float64)
            if (not np.all(np.isfinite(arr)) or np.any(arr != np.trunc(arr))
                    or np.any(arr < np.iinfo(np.int32).min) or np.any(arr > np.iinfo(np.int32).max)):
                raise ValueError(f"{key} must contain int32-compatible integers")
            out[key] = arr.astype(np.int32)

    for key in ("qm_Q", "qm_type", "mm_Q", "mm_type"):
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float32)

    for key in ("qm_coords", "mm_coords"):
        if key in out:
            out[key] = (np.asarray(out[key], dtype=np.float64) * coord_factor).astype(np.float32)

    for key in ("qm_grad_low", "qm_grad_high","mm_grad_low", "mm_grad_high",):
        if key in out:
            out[key] = (np.asarray(out[key], dtype=np.float64) * ffactor).astype(np.float32, copy=False)

    return out


def _load_one(args: Tuple[str, Dict[str, str]],) -> Tuple[str, Dict[str, np.ndarray]]:
    fp, units = args
    frame = _normalize_frame(_load_numpy_frame(fp), **units)
    return fp, frame


def _load_frames(files: Sequence[str],*,workers: int,mp_chunk: int,units: Dict[str, str],verbose: 
                 bool,progress_every: int,t0: float,) -> List[Dict[str, np.ndarray]]:
    results: Dict[str, Dict[str, np.ndarray]] = {}

    if workers <= 1:
        for i, fp in enumerate(files, start=1):
            _, frame = _load_one((fp, units))
            results[fp] = frame

            if i==1 or i % progress_every == 0 or i == len(files):
                print(f"[parse] loaded {i}/{len(files)} files | "
                    f"elapsed {time.time() - t0:.1f}s",flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for start in range(0, len(files), mp_chunk * workers):
                batch = files[start:start + mp_chunk * workers]
                futs = [ex.submit(_load_one, (fp, units)) for fp in batch]
                for fut in as_completed(futs):
                    fp, frame = fut.result()
                    results[fp] = frame
                done = min(start + len(batch), len(files))
                if start==0 or done==len(files) or done//progress_every!=start//progress_every:
                    print(f"[parse] loaded {done}/{len(files)} files | "
                          f"elapsed {time.time() - t0:.1f}s",flush=True)

    return [results[fp] for fp in files]


# -----------------------------------------------------------------------------
# NumPy schema validation / canonicalization
# -----------------------------------------------------------------------------

def _validate_energy_schema(frames: Sequence[Dict[str, np.ndarray]],energy_mode: str,) -> None:
    if energy_mode not in VALID_ENERGY_MODES:
        raise ValueError(f"energy_mode must be one of {sorted(VALID_ENERGY_MODES)}, "
            f"got {energy_mode}")

    for key in ("E_low", "E_high"):
        present = [key in f for f in frames]
        if any(present) and not all(present):
            raise ValueError(f"{key} is present only in some frames; "
                "energy labels must be consistent across the NumPy dataset")

    required = ENERGY_REQUIREMENTS[energy_mode]
    for i, frame in enumerate(frames, start=1):
        missing = [key for key in required if key not in frame]
        if missing:
            fp = str(frame["__file__"][0])
            raise ValueError(f"energy_mode='{energy_mode}' requires {missing}; "
                f"missing in frame {i}: {fp}")


def _gradient_schema(frames: Sequence[Dict[str, np.ndarray]],) -> Tuple[List[str], List[str]]:
    qm_keys = [key for key in ("qm_grad_low", "qm_grad_high")
        if any(key in f for f in frames)]

    for key in qm_keys:
        if not all(key in f for f in frames):
            raise ValueError(f"{key} is present only in some frames; "
                "missing QM targets cannot be zero-filled")

    mm_keys: List[str] = []
    for level in ("low", "high"):
        mm_key = f"mm_grad_{level}"
        qm_key = f"qm_grad_{level}"

        if any(mm_key in f for f in frames) or qm_key in qm_keys:
            mm_keys.append(mm_key)

    return qm_keys, mm_keys


def _require_1d(arr: np.ndarray, key: str) -> None:
    if arr.ndim != 1:
        raise ValueError(f"{key} must have shape (N,), got {arr.shape}")


def _require_3d(arr: np.ndarray, key: str) -> None:
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{key} must have shape (N, 3), got {arr.shape}")


def _check_region_arrays(frame: Dict[str, np.ndarray],*,region: str,n_real: int,allow_padded: bool,) -> None:
    one_d = (("qm_idx", "qm_Z", "qm_Q", "qm_type")
        if region == "qm"
        else ("mm_idx", "mm_Q", "mm_type", "mm_esp"))
    three_d = (("qm_coords", "qm_grad_low", "qm_grad_high")
        if region == "qm"
        else ("mm_coords", "mm_grad_low", "mm_grad_high"))

    for key in one_d:
        if key not in frame:
            continue

        arr = np.asarray(frame[key])
        _require_1d(arr, key)

        valid = (arr.shape[0] >= n_real
            if allow_padded
            else arr.shape[0] == n_real)
        if not valid:
            relation = ">=" if allow_padded else "=="
            raise ValueError(f"{key} length must be {relation} {n_real}; "
                f"got {arr.shape[0]}")

    for key in three_d:
        if key not in frame:
            continue

        arr = np.asarray(frame[key])
        _require_3d(arr, key)

        valid = (arr.shape[0] >= n_real
            if allow_padded
            else arr.shape[0] == n_real)
        if not valid:
            relation = ">=" if allow_padded else "=="
            raise ValueError(f"{key} length must be {relation} {n_real}; "
                f"got {arr.shape[0]}")

    lengths = {key: np.asarray(frame[key]).shape[0]
               for key in one_d + three_d if key in frame}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"{region.upper()} arrays have inconsistent stored lengths: {lengths}")
    mask_key = f"{region}_type"
    if mask_key in frame:
        mask = np.asarray(frame[mask_key])
        if not np.all(np.isfinite(mask)):
            raise ValueError(f"{mask_key} contains nonfinite values")
        active = mask > 0.5
        if np.any(active[n_real:]) or (region == "qm" and not np.all(active[:n_real])):
            raise ValueError(f"{mask_key} conflicts with N_{region}; input padding must be trailing")


def _pad_1d(frame: Dict[str, np.ndarray],key: str,n_real: int,length: int,dtype,) -> np.ndarray:
    if key not in frame or n_real == 0:
        return np.zeros((length,), dtype=dtype)
    return pad1d(np.asarray(frame[key])[:n_real],length,fill=0.0,dtype=dtype,)


def _pad_3d(frame: Dict[str, np.ndarray],key: str,n_real: int,length: int,) -> np.ndarray:
    if key not in frame or n_real == 0:
        return np.zeros((length, 3), dtype=np.float32)
    return pad3(np.asarray(frame[key])[:n_real],length,fill=0.0,dtype=np.float32,)


def _canonicalize_frame(frame: Dict[str, np.ndarray],*,flex: bool,max_qm: Optional[int],max_mm: Optional[int],qm_grad_keys: Sequence[str],
                        mm_grad_keys: Sequence[str],mm_charge_zero_eps: float,esp_eps: float = 1e-12,) -> Dict[str, np.ndarray]:
    if max_mm is not None and max_mm < 0:
        raise ValueError("max_mm must be >= 0 or None")
    if flex and max_qm is not None and max_qm <= 0:
        raise ValueError("flex=True requires max_qm > 0 or None")

    n_qm = _infer_region_count(frame, "qm")
    n_mm = _infer_region_count(frame, "mm")

    if n_qm <= 0:
        raise ValueError("N_qm must be positive")
    if flex and max_qm is not None and n_qm > max_qm:
        raise ValueError(f"N_qm={n_qm} exceeds max_qm={max_qm}")
    if max_mm is not None and n_mm > max_mm:
        raise ValueError(f"N_mm={n_mm} exceeds max_mm={max_mm}")

    for key in ("qm_idx", "qm_Z", "qm_Q", "qm_coords"):
        if key not in frame:
            raise ValueError(f"NumPy input requires {key} for every QM frame")

    if n_mm > 0:
        for key in ("mm_idx", "mm_Q", "mm_coords"):
            if key not in frame:
                raise ValueError(f"N_mm={n_mm} but {key} is missing; "
                    "provide it or use N_mm=0 for a frame without MM")

    _check_region_arrays(frame,region="qm",n_real=n_qm,allow_padded=flex,)
    _check_region_arrays(frame,region="mm",n_real=n_mm,allow_padded=True,)

    # Resolve local lengths; the same canonicalization supports padded and ragged frames.
    max_qm = n_qm if max_qm is None else max_qm
    max_mm = n_mm if max_mm is None else max_mm
    out: Dict[str, np.ndarray] = {}

    for key in ("E_low", "E_high"):
        if key in frame:
            out[key] = frame[key]

    out["N_qm"] = np.asarray([n_qm], dtype=np.int32)
    out["N_mm"] = np.asarray([n_mm], dtype=np.int32)

    if flex:
        out["qm_idx"] = _pad_1d(frame, "qm_idx", n_qm, max_qm, np.int32)
        out["qm_Z"] = _pad_1d(frame, "qm_Z", n_qm, max_qm, np.int32)
        out["qm_Q"] = _pad_1d(frame, "qm_Q", n_qm, max_qm, np.float32)
        out["qm_coords"] = _pad_3d(frame, "qm_coords", n_qm, max_qm)

        if "qm_type" in frame:
            out["qm_type"] = _pad_1d(frame, "qm_type", n_qm, max_qm, np.float32)
        else:
            out["qm_type"] = np.zeros((max_qm,), dtype=np.float32)
            out["qm_type"][:n_qm] = 1.0

        for key in qm_grad_keys:
            if key not in frame:
                raise ValueError(f"{key} must be present in every frame")
            out[key] = _pad_3d(frame, key, n_qm, max_qm)
    else:
        out["qm_idx"] = np.asarray(frame["qm_idx"][:n_qm], dtype=np.int32)
        out["qm_Z"] = np.asarray(frame["qm_Z"][:n_qm], dtype=np.int32)
        out["qm_Q"] = np.asarray(frame["qm_Q"][:n_qm], dtype=np.float32)
        out["qm_coords"] = np.asarray(frame["qm_coords"][:n_qm], dtype=np.float32)

        for key in qm_grad_keys:
            if key not in frame:
                raise ValueError(f"{key} must be present in every frame")
            out[key] = np.asarray(frame[key][:n_qm], dtype=np.float32)

    # MM is normalized to the MNDO-style representation, optionally padded.
    out["mm_idx"] = _pad_1d(frame, "mm_idx", n_mm, max_mm, np.int32)
    out["mm_Q"] = _pad_1d(frame, "mm_Q", n_mm, max_mm, np.float32)
    out["mm_coords"] = _pad_3d(frame, "mm_coords", n_mm, max_mm)

    if "mm_esp" in frame or n_mm == 0:
        out["mm_esp"] = _pad_1d(frame, "mm_esp", n_mm, max_mm, np.float32)

    if "mm_type" in frame:
        out["mm_type"] = _pad_1d(frame, "mm_type", n_mm, max_mm, np.float32)
    else:
        out["mm_type"] = np.zeros((max_mm,), dtype=np.float32)
        out["mm_type"][:n_mm] = 1.0

    for key in mm_grad_keys:
        if key in frame:
            out[key] = _pad_3d(frame, key, n_mm, max_mm)
        elif n_mm == 0:
            out[key] = np.zeros((max_mm, 3), dtype=np.float32)
        else:
            raise ValueError(f"N_mm={n_mm} but {key} is missing from a frame "
                "where that MM target is required")

    if mm_charge_zero_eps >= 0.0 and max_mm:
        zero_q = (np.isfinite(out["mm_Q"])& (np.abs(out["mm_Q"]) <= mm_charge_zero_eps))
        out["mm_type"][zero_q] = 0.0

        for key in mm_grad_keys:
            out[key][zero_q, :] = 0.0

    q64 = out["mm_Q"].astype(np.float64, copy=False)
    invq = np.zeros_like(q64)
    mask = np.abs(q64) > esp_eps
    invq[mask] = 1.0 / q64[mask]

    if "mm_grad_low" in out:
        out["mm_espgrad_low"] = (out["mm_grad_low"].astype(np.float64)*invq[:, None]).astype(np.float32, copy=False)

    if "mm_grad_high" in out:
        out["mm_espgrad_high"] = (out["mm_grad_high"].astype(np.float64)*invq[:, None]).astype(np.float32, copy=False)

    for name in PROVENANCE:
        if name in frame:
            out[name]=np.asarray(str(frame[name].item()))
    out["__file__"] = frame["__file__"]
    return out


def _validate_qm_consistency(frames: Sequence[Dict[str, np.ndarray]],) -> None:
    if not frames:
        return

    first = frames[0]
    n_qm = _scalar_count(first["N_qm"], "N_qm")

    qm_keys = ("qm_idx", "qm_Z", "qm_Q", "qm_coords","qm_grad_low", "qm_grad_high",)

    for frame in frames[1:]:
        if _scalar_count(frame["N_qm"], "N_qm") != n_qm:
            raise ValueError("NumPy frames have different N_qm values; "
                "use flex=True for heterogeneous QM structures")

        for key in qm_keys:
            if (key in frame) != (key in first):
                raise ValueError(f"{key} is not consistently present across frames")
            if key in frame and frame[key].shape != first[key].shape:
                raise ValueError(f"{key} shape differs between frames; "
                    "use flex=True for heterogeneous QM structures")


def _gradient_key_available(frames: Sequence[Dict[str, np.ndarray]],key: str,) -> bool:
    if key == "qm_dgrad":
        required = ("qm_grad_high", "qm_grad_low")
    elif key == "mm_dgrad":
        required = ("mm_grad_high", "mm_grad_low", "mm_type")
    elif key in ("qm_grad_high", "qm_grad_low"):
        required = (key,)
    elif key in ("mm_grad_high", "mm_grad_low"):
        required = (key, "mm_type")
    else:
        required = (key,)

    return all(all(name in frame for name in required)
        for frame in frames)


# -----------------------------------------------------------------------------
# Filtering
# -----------------------------------------------------------------------------

def _energy_filter_mask(frames: Sequence[Dict[str, np.ndarray]],*,energy_outlier: bool,energy_outlier_fence_k: float,
                        de_outlier: bool,de_outlier_fence_k: float,) -> np.ndarray:
    keep = np.ones(len(frames), dtype=bool)

    have_high = all("E_high" in f for f in frames)
    have_low = all("E_low" in f for f in frames)

    if energy_outlier:
        if have_low:
            values = np.concatenate([f["E_low"] for f in frames]).astype(np.float64, copy=False)
            keep &= tukey_keep(values, energy_outlier_fence_k)

        if have_high:
            values = np.concatenate([f["E_high"] for f in frames]).astype(np.float64, copy=False)
            keep &= tukey_keep(values, energy_outlier_fence_k)

    if de_outlier:
        if not (have_high and have_low):
            raise ValueError("de_outlier=True requires both E_high and E_low "
                "in every frame")

        high = np.concatenate([f["E_high"] for f in frames]).astype(np.float64, copy=False)
        low = np.concatenate([f["E_low"] for f in frames]).astype(np.float64, copy=False)

        keep &= tukey_keep(high - low,de_outlier_fence_k,)

    return keep


# -----------------------------------------------------------------------------
# Main adapter
# -----------------------------------------------------------------------------

def iter_numpy_frames(
    paths: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob],
    *,
    energy_mode: str,
    flex: bool = False,
    max_qm: Optional[int] = 500,
    max_mm: Optional[int] = 5000,
    input_units: str = "ev",
    energy_unit: Optional[str] = None,
    gradient_unit: Optional[str] = None,
    coordinate_unit: Optional[str] = None,
    input_gradient_type: str = "gradient",
    workers: int = 1,
    mp_chunk: int = 4,
    compute_deltas: bool = True,
    energy_outlier: bool = True,
    energy_outlier_fence_k: float = 3.5,
    de_outlier: bool = False,
    de_outlier_fence_k: float = 3.5,
    grad_outlier: bool = False,
    grad_outlier_fence_k: float = 3.5,
    grad_outlier_keys: Optional[Sequence[str]] = None,
    grad_outlier_metric: str = "mean_l2",
    mm_charge_zero_eps: float = 0.0,
    write_summary: bool = True,
    summary_json_path: Optional[str] = None,
    summary_txt_path: Optional[str] = None,
    save_numpy: bool = False,
    numpy_save_dir: Optional[str] = None,
    exit_after_parse: bool = False,
    verbose: bool = False,
    progress_every: int = 50,
) -> Iterator[Dict[str, np.ndarray]]:
    units = resolve_input_units(input_units, energy_unit=energy_unit,
                                gradient_unit=gradient_unit, coordinate_unit=coordinate_unit,
                                input_gradient_type=input_gradient_type)
    factor, ffactor, coord_factor = _unit_factors(units)
    if workers < 1 or mp_chunk < 1 or progress_every < 1:
        raise ValueError("workers, mp_chunk and progress_every must be positive")
    if max_mm is not None and max_mm < 0:
        raise ValueError("max_mm must be >= 0 or None")
    if flex and max_qm is not None and max_qm <= 0:
        raise ValueError("max_qm must be positive or None")
    if energy_mode not in VALID_ENERGY_MODES:
        raise ValueError(f"Unknown energy_mode={energy_mode!r}")
    t0 = time.time()

    files = _expand_numpy_paths(paths)
    if verbose:
        print(f"[parse] discovered {len(files)} NumPy frame(s)")
        print(f"[parse] energy: {units['energy_unit']} -> eV (x {factor:.12g})")
        print(f"[parse] derivatives: {units['gradient_unit']} ({input_gradient_type}) -> eV/angstrom (gradient; x {ffactor:.12g})")
        print(f"[parse] coordinates: {units['coordinate_unit']} -> angstrom (x {coord_factor:.12g})")

    raw_frames = _load_frames(
        files,
        workers=workers,
        mp_chunk=mp_chunk,
        units=units,
        verbose=verbose,
        progress_every=progress_every,
        t0=t0,
    )

    _validate_energy_schema(raw_frames, energy_mode)
    qm_grad_keys, mm_grad_keys = _gradient_schema(raw_frames)

    all_frames = [
        _canonicalize_frame(
            frame,
            flex=flex,
            max_qm=max_qm,
            max_mm=max_mm,
            qm_grad_keys=qm_grad_keys,
            mm_grad_keys=mm_grad_keys,
            mm_charge_zero_eps=mm_charge_zero_eps,
        )
        for frame in raw_frames
    ]
    del raw_frames

    if not flex:
        _validate_qm_consistency(all_frames)

    keep = _energy_filter_mask(
        all_frames,
        energy_outlier=energy_outlier,
        energy_outlier_fence_k=energy_outlier_fence_k,
        de_outlier=de_outlier,
        de_outlier_fence_k=de_outlier_fence_k,
    )

    dropped_grad_ranges: List[Tuple[str, float, float]] = []
    if grad_outlier:
        keys = (list(grad_outlier_keys)
            if grad_outlier_keys is not None
            else [
                key
                for key in DEFAULT_GRAD_OUTLIER_KEYS
                if _gradient_key_available(all_frames, key)
            ])

        for key in keys:
            if not _gradient_key_available(all_frames, key):
                if grad_outlier_keys is not None:
                    raise ValueError(f"grad_outlier key '{key}' cannot be computed "
                        "from the arrays available in every frame")
                continue

            scores = collect_gradient_scores(all_frames,key,grad_outlier_metric,)
            keep_key = tukey_keep(scores,grad_outlier_fence_k,)
            keep &= keep_key

            dropped = scores[~keep_key]
            lo, hi = array_range(dropped)
            dropped_grad_ranges.append((key, lo, hi))

    kept_frames = [
        frame
        for frame, flag in zip(all_frames, keep)
        if flag
    ]

    if not kept_frames:
        raise ValueError("Filters removed every frame. Inspect labels and fence settings.")

    stats = compute_energy_stats(kept_frames)
    add_training_targets(
        kept_frames,
        energy_mode=energy_mode,
        stats=stats,
        compute_deltas=compute_deltas,
    )

    if verbose:
        print(f"[parse] energy_mode={energy_mode} | "
            f"kept {len(kept_frames)}/{len(all_frames)} frame(s)")

    if write_summary:
        base_dir = common_input_dir(files)
        json_path = (summary_json_path or os.path.join(base_dir, "parse_summary.json"))
        txt_path = (summary_txt_path or os.path.join(base_dir, "parse_summary.txt"))

        summary = {
            "adapter": "numpy",
            "timestamp": float(time.time()),
            "files": len(files),
            "excluded_files":[str(fp) for fp,ok in zip(files,keep) if not ok],
            "counts": {
                "total_frames": int(len(all_frames)),
                "kept_frames": int(len(kept_frames)),
                "dropped_frames": int(
                    len(all_frames) - len(kept_frames)
                ),
            },
            "settings": {
                "energy_mode": energy_mode,
                "flex": bool(flex),
                "max_qm": int(max_qm) if flex and max_qm is not None else None,
                "max_mm": int(max_mm) if max_mm is not None else None,
                "input_units": input_units,
                **units,
                "output_units": {"energy": "eV", "gradient": "eV/angstrom", "coordinates": "angstrom", "charge": "e", "mm_espgrad": "eV/(e*angstrom)"},
                "conversion_factors": {"energy": factor, "gradient_signed": ffactor, "coordinates": coord_factor},
                "output_gradient_type": "gradient",
                "energy_outlier": bool(energy_outlier),
                "energy_outlier_fence_k": float(
                    energy_outlier_fence_k
                ),
                "de_outlier": bool(de_outlier),
                "de_outlier_fence_k": float(
                    de_outlier_fence_k
                ),
                "grad_outlier": bool(grad_outlier),
                "grad_outlier_fence_k": float(
                    grad_outlier_fence_k
                ),
                "grad_outlier_keys": (
                    list(grad_outlier_keys)
                    if grad_outlier_keys is not None
                    else None
                ),
                "grad_outlier_metric": grad_outlier_metric,
                "mm_charge_zero_eps": float(mm_charge_zero_eps),
            },
            "stats": stats,
            "notes": (
                "Statistics are computed on kept frames. "
                "All yielded arrays use mlp_qmmm working units."
            ),
        }

        atomic_write(json_path,json.dumps(summary, indent=2, sort_keys=True),)

        lines = [
            "=== QMMM Parse Summary ===",
            "adapter: numpy",
            (
                f"frames: total={len(all_frames)} "
                f"kept={len(kept_frames)} "
                f"dropped={len(all_frames) - len(kept_frames)}"
            ),
            f"energy_mode = {energy_mode}",
            f"flex = {flex}",
            f"input_units = {input_units}",
            f"energy_unit = {units['energy_unit']} -> eV (x {factor:.12g})",
            f"gradient_unit = {units['gradient_unit']} -> eV/angstrom (signed x {ffactor:.12g})",
            f"coordinate_unit = {units['coordinate_unit']} -> angstrom (x {coord_factor:.12g})",
            f"input_gradient_type = {input_gradient_type}",
            "output_gradient_type = gradient",
            (
                f"max_qm = {max_qm}, max_mm = {max_mm}"
                if flex
                else f"max_qm = unused, max_mm = {max_mm}"
            ),
            "",
        ]
        atomic_write(txt_path, "\n".join(lines))

    if save_numpy:
        base_dir = common_input_dir(files)
        save_dir = (numpy_save_dir or os.path.join(base_dir, "parsed_numpy"))
        written = save_frames_numpy(kept_frames,save_dir,prefix="frame",)
        if verbose:
            print(f"[parse] wrote {len(written)} frame-wise NumPy file(s) "
                f"-> {save_dir}")

    if exit_after_parse:
        if verbose:
            print("[parse] exit_after_parse=True -> stopping before trainer")
        raise SystemExit(0)

    total = len(kept_frames)
    if verbose:
        print(f"[parse] yielding {total} frame(s)")

    for i, frame in enumerate(kept_frames, start=1):
        if verbose and (i % max(1, total // 10) == 0 or i == total):
            print(f"[parse] yield progress {i}/{total}")
        yield frame


def _adapter_universal(
    path: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob],
    *,
    energy_mode: str,
    flex: bool = False,
    max_qm: Optional[int] = 500,
    max_mm: Optional[int] = 5000,
    input_units: str = "ev",
    energy_unit: Optional[str] = None,
    gradient_unit: Optional[str] = None,
    coordinate_unit: Optional[str] = None,
    input_gradient_type: str = "gradient",
    workers: int = 1,
    mp_chunk: int = 4,
    compute_deltas: bool = True,
    energy_outlier: bool = True,
    energy_outlier_fence_k: float = 3.5,
    de_outlier: bool = False,
    de_outlier_fence_k: float = 3.5,
    grad_outlier: bool = False,
    grad_outlier_fence_k: float = 3.5,
    grad_outlier_keys: Optional[Sequence[str]] = None,
    grad_outlier_metric: str = "mean_l2",
    mm_charge_zero_eps: float = 0.0,
    write_summary: bool = True,
    summary_json_path: Optional[str] = None,
    summary_txt_path: Optional[str] = None,
    save_numpy: bool = False,
    numpy_save_dir: Optional[str] = None,
    exit_after_parse: bool = False,
    verbose: bool = False,
    progress_every: int = 50,
    **_legacy_ignored,
) -> List[Dict[str, np.ndarray]]:
    if _legacy_ignored:
        print(
            "[parse] note: ignoring legacy kwargs:",
            ", ".join(sorted(_legacy_ignored.keys())),
        )

    return list(
        iter_numpy_frames(
            path,
            energy_mode=energy_mode,
            flex=flex,
            max_qm=max_qm,
            max_mm=max_mm,
            input_units=input_units,
            energy_unit=energy_unit,
            gradient_unit=gradient_unit,
            coordinate_unit=coordinate_unit,
            input_gradient_type=input_gradient_type,
            workers=workers,
            mp_chunk=mp_chunk,
            compute_deltas=compute_deltas,
            energy_outlier=energy_outlier,
            energy_outlier_fence_k=energy_outlier_fence_k,
            de_outlier=de_outlier,
            de_outlier_fence_k=de_outlier_fence_k,
            grad_outlier=grad_outlier,
            grad_outlier_fence_k=grad_outlier_fence_k,
            grad_outlier_keys=grad_outlier_keys,
            grad_outlier_metric=grad_outlier_metric,
            mm_charge_zero_eps=mm_charge_zero_eps,
            write_summary=write_summary,
            summary_json_path=summary_json_path,
            summary_txt_path=summary_txt_path,
            save_numpy=save_numpy,
            numpy_save_dir=numpy_save_dir,
            exit_after_parse=exit_after_parse,
            verbose=verbose,
            progress_every=progress_every,
        )
    )


register_adapter("numpy", _adapter_universal)
register_adapter("numpy_folder", _adapter_universal)


def iter_canonical_numpy_frames(files, *, chunk_frames=128, **kwargs):
    """Multisystem reader: bounded, ordered raw loading and canonical conversion.

    A single parser process pool is reused across chunks. No energy statistics,
    outlier decisions, padding across frames, or source exports occur here.
    Optional unrequested labels may vary across frames; required supervision
    is checked by the shared data layer. Legacy iter_numpy_frames is unchanged.
    """
    import inspect
    from contextlib import nullcontext
    from mlp_qmmm.a_input_types.utils import _DELTA_FIELDS, _difference
    unknown=set(kwargs)-set(inspect.signature(iter_numpy_frames).parameters)
    if unknown: raise ValueError(f'Unknown NumPy adapter options: {sorted(unknown)}')
    mode=kwargs['energy_mode']; flex=kwargs.get('flex',False)
    max_qm=kwargs.get('max_qm',500); max_mm=kwargs.get('max_mm',5000)
    workers=int(kwargs.get('workers',1)); mp_chunk=int(kwargs.get('mp_chunk',4)); chunk_frames=int(chunk_frames)
    if min(workers,mp_chunk,chunk_frames)<1: raise ValueError('Parser workers and chunk sizes must be positive')
    units=resolve_input_units(kwargs.get('input_units','ev'),**{k:kwargs[k] for k in ('energy_unit','gradient_unit','coordinate_unit','input_gradient_type') if k in kwargs})
    pool=ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext(None)
    with pool as ex:
        for start in range(0,len(files),chunk_frames):
            tasks=((fp,units) for fp in files[start:start+chunk_frames])
            loaded=ex.map(_load_one,tasks,chunksize=mp_chunk) if ex is not None else map(_load_one,tasks)
            for fp,raw in loaded:
                _validate_energy_schema([raw],mode)
                qm_keys=[k for k in ('qm_grad_high','qm_grad_low') if k in raw]
                mm_keys=[k for k in ('mm_grad_high','mm_grad_low') if k in raw]
                f=_canonicalize_frame(raw,flex=flex,max_qm=max_qm,max_mm=max_mm,qm_grad_keys=qm_keys,mm_grad_keys=mm_keys,mm_charge_zero_eps=kwargs.get('mm_charge_zero_eps',0.0))
                for key,(hi,lo) in _DELTA_FIELDS.items():
                    if hi in f and lo in f: f[key]=_difference(f[hi],f[lo],key=key).astype(np.float32)
                yield f
            if kwargs.get('verbose',False): print(f'[parse] canonicalized {min(start+chunk_frames,len(files))}/{len(files)}',flush=True)
