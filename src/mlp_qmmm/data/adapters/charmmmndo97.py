from __future__ import annotations
from typing import List, Dict, Tuple
import numpy as np
from .utils import (
    KCALMOL_TO_EV,
    expect_header as _expect_header,
    pad1d as _pad1d,
    pad3 as _pad3,
    read_first_tokens_as_int as _read_first_tokens_as_int,
    read_tail as _read_tail,
)


def _parse_one_frame_abs(
    lines: List[str],
    k: int,
    *,
    max_mm: int,
    mm_charge_zero_eps: float = 0.0,
    esp_eps: float = 1e-12,
) -> Tuple[Dict[str, np.ndarray], int]:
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
        raise ValueError(
            f"N_mm={N_mm_raw} exceeds max_mm={max_mm}. "
            "Increase adapter_kwargs.max_mm or reduce MM selection."
        )

    mm_idx_pad = _pad1d(mm_idx, max_mm, fill=0, dtype=np.int32)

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
        # Preserve absolute-energy precision until shared target construction.
        "E_low": np.asarray([E_low], dtype=np.float64),
        "E_high": np.asarray([E_high], dtype=np.float64),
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


def read(path, source):
    with open(path) as stream:
        lines = (t.strip() for t in stream if t.strip())
        for line in lines:
            if not line.startswith("!E:"):
                continue
            block = [line]
            for region in ("QM", "MM"):
                header = next(lines)
                count = int(header.split()[2])
                block.append(header)
                block.extend(next(lines) for _ in range(count))
            yield _parse_one_frame_abs(block, 0, max_mm=count, mm_charge_zero_eps=-1.0)[
                0
            ]
