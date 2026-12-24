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

from typing import List, Sequence, Tuple
import numpy as np

KCALMOL_TO_EV = 0.0433641153087705


def parse_numeric_row(line: str) -> np.ndarray:
    return np.asarray([float(t) for t in line.strip().split()], dtype=np.float64)


def expect_header(lines: List[str], i: int, prefix: str) -> None:
    if i < 0 or i >= len(lines) or not lines[i].startswith(prefix):
        got = lines[i][:80] if 0 <= i < len(lines) else "<EOF>"
        raise ValueError(f"Expected header '{prefix}', got: {got}")


def _check_row_bounds(lines: Sequence[str], start: int, nrows: int) -> None:
    if start < 0 or nrows < 0 or start + nrows > len(lines):
        raise ValueError(
            f"Invalid row range: start={start}, nrows={nrows}, available={len(lines)}"
        )


def read_tail(lines: List[str], start: int, nrows: int, keep_cols: int) -> np.ndarray:
    _check_row_bounds(lines, start, nrows)
    if keep_cols <= 0:
        raise ValueError("keep_cols must be positive")
    out = np.empty((nrows, keep_cols), dtype=np.float64)
    for r, i in enumerate(range(start, start + nrows)):
        row = parse_numeric_row(lines[i])
        if row.size < keep_cols:
            raise ValueError(
                f"Row too short at line {i}: need >= {keep_cols}, got {row.size}"
            )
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
        if (
            not np.isfinite(value)
            or not value.is_integer()
            or not limits.min <= value <= limits.max
        ):
            raise ValueError(f"Invalid int32 token at line {i}: {tokens[0]!r}")
        out[r] = int(value)
    return out


# -----------------------------------------------------------------------------
# 04. Array / shape helpers (optional padding, no dataset-wide constraints)
# -----------------------------------------------------------------------------


def _pad_array(
    a: np.ndarray, L: int, trailing_shape: Tuple[int, ...], fill: float, dtype
) -> np.ndarray:
    a = np.asarray(a)
    # Accept the historical empty-array convention for empty MM regions.
    if a.shape == (0,) and trailing_shape:
        a = a.reshape((0,) + trailing_shape)
    if a.ndim != 1 + len(trailing_shape) or a.shape[1:] != trailing_shape:
        raise ValueError(f"Expected shape (N,){trailing_shape}, got {a.shape}")
    if L < 0 or a.shape[0] > L:
        raise ValueError(f"Cannot pad {a.shape[0]} rows to capacity {L}")
    out = np.full((L,) + trailing_shape, fill, dtype=dtype)
    out[: a.shape[0]] = a.astype(dtype, copy=False)
    return out


def pad1d(a: np.ndarray, L: int, fill: float = 0.0, dtype=np.float32) -> np.ndarray:
    return _pad_array(a, L, (), fill, dtype)


def pad3(a: np.ndarray, L: int, fill: float = 0.0, dtype=np.float32) -> np.ndarray:
    return _pad_array(a, L, (3,), fill, dtype)


# -----------------------------------------------------------------------------
# 05. Canonical frame validation (opt-in, adapter-independent)
# -----------------------------------------------------------------------------
