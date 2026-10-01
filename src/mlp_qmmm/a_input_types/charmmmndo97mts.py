# mlp_qmmm/a_input_types/charmmmndo97mts.py
from __future__ import annotations

"""Adapter for CHARMM MNDO97 MTS logs.

## READS

Per frame:
E_low, E_high, N_qm, N_mm, qm_idx, qm_Z, qm_Q, qm_coords, qm_grad_low, qm_grad_high, 
mm_idx, mm_type, mm_Q, mm_coords, mm_grad_low, mm_grad_high
__file__

## UNITS: Input -> mlp_qmmm 

Energy:      kcal/mol      -> eV
Coordinates: Angstrom      -> Angstrom
Gradients:   kcal/mol/A    -> eV/A
Charges:     e             -> e

##  DERIVED

mm_espgrad_low  = mm_grad_low  / mm_Q
mm_espgrad_high = mm_grad_high / mm_Q

After kept-frame statistics:
E_high_dm, E_low_dm, energy
dE              for diff* modes
qm_dgrad         when compute_deltas=True
mm_dgrad         when compute_deltas=True
mm_espgrad_d     when compute_deltas=True

## OPTIONS / DEFAULTS

max_mm = 5000
workers = 1
mp_chunk = 4
compute_deltas = True

energy_mode = None
diff | diff_demean | diff_divmean | diff_zscore
high | high_demean | low | low_demean
None -> diff_demean if demean=True, else diff

demean = True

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
writes one frame_XXXXXX.npz per kept frame

exit_after_parse = False

verbose = False
progress_every = 50

## Notes

* MM arrays are padded to max_mm; QM arrays are not padded.
* mm_type = 1.0 for real MM sites and 0.0 for padded/masked sites.
* Zero-charge MM sites are masked using mm_charge_zero_eps.
* Statistics are computed on kept frames only.
* Backward compatibility preserved with 0.2
  """

from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union
import glob  # retained at module scope for compatibility with the old module
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from mlp_qmmm.a_parser import register_adapter
from mlp_qmmm.a_input_types.utils import (
    DEFAULT_GRAD_OUTLIER_KEYS,
    EV_TO_KCALMOL,
    KCALMOL_TO_EV,
    PathLikeOrGlob,
    SCI,
    add_training_targets,
    array_range,
    atomic_write as _atomic_write,
    collect_gradient_scores,
    common_input_dir,
    compute_energy_stats,
    expand_input_paths,
    expand_paths as _expand_paths,
    expect_header as _expect_header,
    pad1d as _pad1d,
    pad3 as _pad3,
    parse_numeric_row as _parse_numeric_row,
    read_first_tokens_as_int as _read_first_tokens_as_int,
    read_tail as _read_tail,
    resolve_energy_mode,
    save_frames_numpy,
    tukey_keep as _tukey_keep,
)


def _parse_one_frame_abs(lines: List[str],k: int,*,max_mm: int,mm_charge_zero_eps: float = 0.0,
                         esp_eps: float = 1e-12,) -> Tuple[Dict[str, np.ndarray], int]:
    """Parse one CHARMM MNDO97-MTS frame into canonical arrays."""
    _expect_header(lines, k, "!E:")
    parts = lines[k].split()
    if len(parts) < 3:
        raise ValueError(f"!E: line must have two numbers after '!E:'; got: {lines[k]}")

    # First token is E_high, second is E_low, both kcal/mol -> store as eV.
    E_high = float(parts[1]) * KCALMOL_TO_EV
    E_low = float(parts[2]) * KCALMOL_TO_EV
    k += 1

    _expect_header(lines, k, "!QM region:")
    N_qm = int(lines[k].split()[2])
    k += 1

    qm_idx = _read_first_tokens_as_int(lines, k, N_qm)
    qm = _read_tail(lines, k, N_qm, 11)
    k += N_qm

    qm_Z = qm[:, 0].astype(np.int32, copy=False)
    qm_Q = qm[:, 1].astype(np.float32, copy=False)
    qm_xyz = qm[:, 2:5].astype(np.float32, copy=False)

    # FIRST triplet is HIGH, SECOND is LOW.
    qm_gH = (qm[:, 5:8] * KCALMOL_TO_EV).astype(np.float32, copy=False)
    qm_gL = (qm[:, 8:11] * KCALMOL_TO_EV).astype(np.float32, copy=False)

    _expect_header(lines, k, "!MM region:")
    N_mm_raw = int(lines[k].split()[2])
    k += 1

    mm_idx = _read_first_tokens_as_int(lines, k, N_mm_raw)
    mm = _read_tail(lines, k, N_mm_raw, 11)
    k += N_mm_raw

    mm_type = mm[:, 0].astype(np.float32, copy=False)  # 1 real, 0 pad
    mm_Q = mm[:, 1].astype(np.float32, copy=False)
    mm_xyz = mm[:, 2:5].astype(np.float32, copy=False)

    # FIRST triplet is HIGH, SECOND is LOW.
    mm_gH = (mm[:, 5:8] * KCALMOL_TO_EV).astype(np.float32, copy=False)
    mm_gL = (mm[:, 8:11] * KCALMOL_TO_EV).astype(np.float32, copy=False)

    if N_mm_raw > max_mm:
        raise ValueError(f"N_mm={N_mm_raw} exceeds max_mm={max_mm}. "
            "Increase adapter_kwargs.max_mm or reduce MM selection.")

    mm_idx_pad = np.zeros((max_mm,), dtype=np.int32)
    if mm_idx.size:
        mm_idx_pad[:mm_idx.size] = mm_idx

    mm_type_pad = _pad1d(mm_type, max_mm, fill=0.0, dtype=np.float32)
    mm_Q_pad = _pad1d(mm_Q, max_mm, fill=0.0, dtype=np.float32)
    mm_xyz_pad = _pad3(mm_xyz, max_mm, fill=0.0, dtype=np.float32)
    mm_gH_pad = _pad3(mm_gH, max_mm, fill=0.0, dtype=np.float32)
    mm_gL_pad = _pad3(mm_gL, max_mm, fill=0.0, dtype=np.float32)

    # Mask zero-charge MM sites (dummy atoms).
    if mm_charge_zero_eps >= 0.0:
        zero_q_mask = np.isfinite(mm_Q_pad) & (np.abs(mm_Q_pad) <= mm_charge_zero_eps)
        if np.any(zero_q_mask):
            mm_type_pad[zero_q_mask] = 0.0
            mm_gH_pad[zero_q_mask, :] = 0.0
            mm_gL_pad[zero_q_mask, :] = 0.0

    # ESP-like per-charge gradient = (dE/dR)/q; guard zero/near-zero q.
    q64 = mm_Q_pad.astype(np.float64, copy=False)
    invq = np.zeros_like(q64)
    mask = np.abs(q64) > esp_eps
    invq[mask] = 1.0 / q64[mask]
    espH = (mm_gH_pad.astype(np.float64) * invq[:, None]).astype(np.float32, copy=False)
    espL = (mm_gL_pad.astype(np.float64) * invq[:, None]).astype(np.float32, copy=False)

    rec: Dict[str, np.ndarray] = {
        "E_low": np.asarray([E_low], dtype=np.float32),
        "E_high": np.asarray([E_high], dtype=np.float32),
        "N_qm": np.asarray([N_qm], dtype=np.int32),
        "N_mm": np.asarray([N_mm_raw], dtype=np.int32),
        "qm_idx": qm_idx.astype(np.int32, copy=False),
        "qm_Z": qm_Z,
        "qm_Q": qm_Q,
        "qm_coords": qm_xyz,
        "qm_grad_low": qm_gL,
        "qm_grad_high": qm_gH,
        "mm_idx": mm_idx_pad,
        "mm_type": mm_type_pad,
        "mm_Q": mm_Q_pad,
        "mm_coords": mm_xyz_pad,
        "mm_grad_low": mm_gL_pad,
        "mm_grad_high": mm_gH_pad,
        "mm_espgrad_low": espL,
        "mm_espgrad_high": espH,
    }
    return rec, k


def _parse_file_abs(args: Tuple[str, int, float],) -> Tuple[str, List[Dict[str, np.ndarray]]]:
    """Parse all frames from one CHARMM MNDO97-MTS log file."""
    fp, max_mm, mm_charge_zero_eps = args
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    frames: List[Dict[str, np.ndarray]] = []
    k = 0
    while k < len(lines):
        if not lines[k].startswith("!E:"):
            k += 1
            continue
        rec, k = _parse_one_frame_abs(
            lines,
            k,
            max_mm=max_mm,
            mm_charge_zero_eps=mm_charge_zero_eps,
        )
        rec["__file__"] = np.asarray([fp], dtype=object)
        frames.append(rec)

    return fp, frames


def iter_charmmmndo97mts_frames(
    paths: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob],
    *,
    max_mm: int = 5000,
    workers: int = 1,
    mp_chunk: int = 4,
    compute_deltas: bool = True,
    # Energy scaling
    demean: bool = True,
    energy_mode: Optional[str] = None,
    # Energy outlier filtering
    energy_outlier: bool = True,
    energy_outlier_fence_k: float = 3.5,
    de_outlier: bool = False,
    de_outlier_fence_k: float = 3.5,
    # Gradient outlier controls (QM + MM)
    grad_outlier: bool = False,
    grad_outlier_fence_k: float = 3.5,
    grad_outlier_keys: Optional[Sequence[str]] = None,
    grad_outlier_metric: str = "mean_l2",
    # Mask zero-charge MM sites
    mm_charge_zero_eps: float = 0.0,
    # Parse summary sidecars
    write_summary: bool = True,
    summary_json_path: Optional[str] = None,
    summary_txt_path: Optional[str] = None,
    # Optional frame-wise NumPy export and independent early exit
    save_numpy: bool = False,
    numpy_save_dir: Optional[str] = None,
    exit_after_parse: bool = False,
    verbose: bool = False,
    progress_every: int = 50,
) -> Iterator[Dict[str, np.ndarray]]:
    """Parse/filter/stat/target; optionally save/exit; otherwise yield kept frames."""
    t0 = time.time()

    # ---------- Build file list ----------
    files = expand_input_paths(paths)
    if verbose:
        print(f"[parse] discovered {len(files)} file(s)")

    # ---------- Phase 1: parse per file ----------
    results: Dict[str, List[Dict[str, np.ndarray]]] = {}
    if workers <= 1:
        if verbose:
            print("[parse] workers=1 → sequential parsing")
        for i, fp in enumerate(files, start=1):
            _, frames = _parse_file_abs((fp, max_mm, mm_charge_zero_eps))
            results[fp] = frames
            if verbose and (i % progress_every == 0 or i == len(files)):
                print(f"[parse] parsed {i}/{len(files)} files | "
                    f"elapsed {time.time() - t0:.1f}s")
    else:
        if verbose:
            print(f"[parse] multiprocessing: workers={workers}, "
                f"mp_chunk={mp_chunk}")
        for start in range(0, len(files), mp_chunk * workers):
            batch = files[start:start + mp_chunk * workers]
            if verbose:
                print(f"[parse] submit batch: {start + 1}.."
                    f"{start + len(batch)} of {len(files)}")
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(_parse_file_abs,(fp, max_mm, mm_charge_zero_eps),)
                    for fp in batch
                ]
                for _fut in as_completed(futs):
                    fp, frames = _fut.result()
                    results[fp] = frames
            if verbose:
                done = min(start + len(batch), len(files))
                print(f"[parse] completed {done}/{len(files)} files | "
                    f"elapsed {time.time() - t0:.1f}s")

    # ---------- Phase 1.5: collect in stable order ----------
    all_frames: List[Dict[str, np.ndarray]] = []
    for fp in files:
        all_frames.extend(results.get(fp, []))

    if not all_frames:
        if verbose:
            print("[parse] no frames found; exiting")
        if exit_after_parse:
            raise SystemExit(0)
        return

    # ---------- Phase 2: outlier filtering ----------
    E_low_all = np.concatenate([f["E_low"] for f in all_frames]).astype(np.float64, copy=False)
    E_high_all = np.concatenate([f["E_high"] for f in all_frames]).astype(np.float64, copy=False)
    dE_all = E_high_all - E_low_all

    if energy_outlier or de_outlier:
        keep_lo = (_tukey_keep(E_low_all, energy_outlier_fence_k)
            if energy_outlier
            else np.ones_like(E_low_all, dtype=bool))
        keep_hi = (_tukey_keep(E_high_all, energy_outlier_fence_k)
            if energy_outlier
            else np.ones_like(E_high_all, dtype=bool))
        keep_de = (_tukey_keep(dE_all, de_outlier_fence_k)
            if de_outlier
            else np.ones_like(dE_all, dtype=bool))
        keep = keep_lo & keep_hi & keep_de
    else:
        keep = np.ones(len(all_frames), dtype=bool)
        if verbose:
            print("[parse] energy-outlier filter: disabled")

    dropped_grad_ranges: List[Tuple[str, float, float]] = []
    if grad_outlier:
        keys = (list(grad_outlier_keys)
            if grad_outlier_keys
            else list(DEFAULT_GRAD_OUTLIER_KEYS))

        for kname in keys:
            try:
                sc = collect_gradient_scores(all_frames,kname,grad_outlier_metric,)
            except KeyError:
                continue

            keep_k = _tukey_keep(sc, grad_outlier_fence_k)
            dropped = sc[~keep_k]
            lo = float(np.nanmin(dropped)) if dropped.size else 0.0
            hi = float(np.nanmax(dropped)) if dropped.size else 0.0
            dropped_grad_ranges.append((kname, lo, hi))
            keep = keep & keep_k

    kept_frames = [f for f, kf in zip(all_frames, keep) if kf]
    if len(kept_frames) == 0:
        kept_frames = all_frames
        if verbose:
            print("[parse] outlier filter(s) would drop all frames → "
                "disabled for this dataset.")
    else:
        if verbose:
            total = len(all_frames)
            dropped = total - len(kept_frames)
            lo_rng = (array_range(E_low_all[~_tukey_keep(E_low_all, energy_outlier_fence_k)])
                if energy_outlier
                else (0.0, 0.0))
            hi_rng = (array_range(E_high_all[~_tukey_keep(E_high_all, energy_outlier_fence_k)])
                if energy_outlier
                else (0.0, 0.0))
            de_rng = (array_range(dE_all[~_tukey_keep(dE_all, de_outlier_fence_k)])
                if de_outlier
                else (0.0, 0.0))
            line = (f"[parse] outlier filter: kept {len(kept_frames)}/{total} "
                f"(dropped {dropped}) | "
                f"E_low dropped [{SCI.format(lo_rng[0])}, "
                f"{SCI.format(lo_rng[1])}] | "
                f"E_high dropped [{SCI.format(hi_rng[0])}, "
                f"{SCI.format(hi_rng[1])}] | "
                f"dE dropped [{SCI.format(de_rng[0])}, "
                f"{SCI.format(de_rng[1])}]")
            if dropped_grad_ranges:
                for nm, lo, hi in dropped_grad_ranges:
                    line += (f" | {nm} dropped [{SCI.format(lo)}, "
                        f"{SCI.format(hi)}]")
            print(line)

    # ---------- Phase 3: compute stats on KEPT frames ----------
    stats = compute_energy_stats(kept_frames)

    E_low_mean_eV = stats["E_low_mean_eV"]
    E_high_mean_eV = stats["E_high_mean_eV"]
    dE_mean_eV = stats["dE_mean_eV"]
    dE_std_eV = stats["dE_std_eV"]

    E_low_mean_kcal = stats["E_low_mean_kcal"]
    E_high_mean_kcal = stats["E_high_mean_kcal"]
    dE_mean_kcal = stats["dE_mean_kcal"]
    dE_std_kcal = stats["dE_std_kcal"]

    energy_mode = resolve_energy_mode(energy_mode, demean)

    if verbose:
        print(f"[parse] energy_mode={energy_mode} | (kept) "
            f"E_high_mean={SCI.format(E_high_mean_eV)} eV, "
            f"E_low_mean={SCI.format(E_low_mean_eV)} eV, "
            f"dE_mean={SCI.format(dE_mean_eV)} eV, "
            f"dE_std={SCI.format(dE_std_eV)} eV")

    # ---------- Phase 3.5: write parse summary BEFORE yielding ----------
    if write_summary:
        base_dir = common_input_dir(files)
        json_path = summary_json_path or os.path.join(base_dir, "parse_summary.json")
        txt_path = summary_txt_path or os.path.join(base_dir, "parse_summary.txt")

        summary = {
            "adapter": "charmmmndo97mts",
            "timestamp": float(time.time()),
            "files": len(files),
            "counts": {
                "total_frames": int(len(all_frames)),
                "kept_frames": int(len(kept_frames)),
                "dropped_frames": int(
                    len(all_frames) - len(kept_frames)
                ),
            },
            "settings": {
                "energy_mode": energy_mode,
                "energy_outlier": bool(energy_outlier),
                "energy_outlier_fence_k": float(
                    energy_outlier_fence_k
                ),
                "de_outlier": bool(de_outlier),
                "de_outlier_fence_k": float(de_outlier_fence_k),
                "grad_outlier": bool(grad_outlier),
                "grad_outlier_fence_k": float(
                    grad_outlier_fence_k
                ),
                "grad_outlier_keys": (
                    list(grad_outlier_keys)
                    if grad_outlier_keys
                    else None
                ),
                "grad_outlier_metric": grad_outlier_metric,
                "mm_charge_zero_eps": float(mm_charge_zero_eps),
            },
            "stats_eV": {
                "E_high_mean": E_high_mean_eV,
                "E_low_mean": E_low_mean_eV,
                "dE_mean": dE_mean_eV,
                "dE_std": dE_std_eV,
            },
            "stats_kcal_per_mol": {
                "E_high_mean": E_high_mean_kcal,
                "E_low_mean": E_low_mean_kcal,
                "dE_mean": dE_mean_kcal,
                "dE_std": dE_std_kcal,
            },
            "notes": (
                "Means/std computed over KEPT frames after outlier/gradient "
                "filtering. Energies in frames are stored as eV."
            ),
        }
        _atomic_write(json_path,json.dumps(summary, indent=2, sort_keys=True),)

        txt_lines = [
            "=== QMMM Parse Summary ===",
            "adapter: charmmndo97mts",
            (
                "timestamp: "
                f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(summary['timestamp']))}"
            ),
            f"files: {len(files)}",
            (
                f"frames: total={len(all_frames)} "
                f"kept={len(kept_frames)} "
                f"dropped={len(all_frames) - len(kept_frames)}"
            ),
            "",
            "settings:",
            f"  energy_mode = {energy_mode}",
            (
                f"  energy_outlier = {energy_outlier} "
                f"(k={energy_outlier_fence_k})"
            ),
            f"  de_outlier = {de_outlier} (k={de_outlier_fence_k})",
            (
                f"  grad_outlier = {grad_outlier} "
                f"(k={grad_outlier_fence_k}, metric={grad_outlier_metric})"
            ),
            (
                "  grad_outlier_keys = "
                f"{list(grad_outlier_keys) if grad_outlier_keys else 'default'}"
            ),
            f"  mm_charge_zero_eps = {mm_charge_zero_eps}",
            "",
            "stats (eV):",
            f"  E_high_mean = {SCI.format(E_high_mean_eV)}",
            f"  E_low_mean  = {SCI.format(E_low_mean_eV)}",
            f"  dE_mean     = {SCI.format(dE_mean_eV)}",
            f"  dE_std      = {SCI.format(dE_std_eV)}",
            "",
            "stats (kcal/mol):",
            f"  E_high_mean = {SCI.format(E_high_mean_kcal)}",
            f"  E_low_mean  = {SCI.format(E_low_mean_kcal)}",
            f"  dE_mean     = {SCI.format(dE_mean_kcal)}",
            f"  dE_std      = {SCI.format(dE_std_kcal)}",
            "",
            "Note: summary written before dataset is yielded to training.",
            "",
        ]
        _atomic_write(txt_path, "\n".join(txt_lines))

        if verbose:
            print(f"[parse] wrote summary JSON → {json_path}")
            print(f"[parse] wrote summary TXT  → {txt_path}")

    # ---------- Phase 4: write targets per kept frame ----------
    add_training_targets(kept_frames,energy_mode=energy_mode,stats=stats,compute_deltas=compute_deltas,)

    # ---------- Phase 4.5: optional frame-wise NumPy save ----------
    if save_numpy:
        base_dir = common_input_dir(files)
        save_dir = numpy_save_dir or os.path.join(base_dir, "parsed_numpy")
        written = save_frames_numpy(kept_frames, save_dir, prefix="frame")
        if verbose:
            print(f"[parse] wrote {len(written)} frame-wise NumPy file(s) "
                f"→ {save_dir}")

    # ---------- Phase 4.75: optional stop before trainer ----------
    if exit_after_parse:
        if verbose:
            print("[parse] exit_after_parse=True → stopping before trainer")
        raise SystemExit(0)

    # ---------- Phase 5: yield ONLY KEPT frames ----------
    total = len(kept_frames)
    if verbose:
        print(f"[parse] yielding {total} frame(s)")
    for i, f in enumerate(kept_frames, start=1):
        if verbose and (i % max(1, total // 10) == 0 or i == total):
            print(f"[parse] yield progress {i}/{total}")
        yield f


def _adapter_universal(
    path: Union[Sequence[PathLikeOrGlob], PathLikeOrGlob],
    *,
    max_mm: int = 5000,
    workers: int = 1,
    mp_chunk: int = 4,
    compute_deltas: bool = True,
    demean: bool = True,
    energy_mode: Optional[str] = None,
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
        print("[parse] note: ignoring legacy outlier_* kwargs:",
            ", ".join(sorted(_legacy_ignored.keys())),)

    return list(
        iter_charmmmndo97mts_frames(
            path,
            max_mm=max_mm,
            workers=workers,
            mp_chunk=mp_chunk,
            compute_deltas=compute_deltas,
            demean=demean,
            energy_mode=energy_mode,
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


register_adapter("charmmmndo97mts", _adapter_universal)
