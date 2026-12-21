"""Streaming extended and unlabeled NPZ profiling in physical units."""

import glob
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from .a_input_types.numpy_folder import NUMPY_INPUT_KEYS, _normalize_frame
from .core.data import canonical_frame, infer_species

META = (
    "system_id",
    "trajectory_id",
    "window_id",
    "frame_id",
    "md_step",
    "time_ps",
    "formal_charge",
    "multiplicity",
    "source_method",
    "model_id",
)
UNITS = dict(
    coordinate_unit="angstrom",
    energy_unit="ev",
    gradient_unit="ev/angstrom",
    input_gradient_type="gradient",
)


def files(c):
    paths = c["input"]
    found = set()
    for s in [paths] if isinstance(paths, str) else paths:
        matches = [
            Path(p).resolve()
            for p in glob.glob(s, recursive=True)
            if p.endswith(".npz")
        ]
        if not matches:
            raise ValueError(f"No NPZ files matched {s}")
        found.update(matches)
    return sorted(found)


def read_frame(path, units):
    with np.load(path, allow_pickle=False) as data:
        raw = {k: data[k] for k in NUMPY_INPUT_KEYS if k in data}
        meta = {k: str(data[k].item()) for k in META if k in data}
    if not set(units) <= set(UNITS):
        raise ValueError("Unexpected units key. Use " + str(sorted(UNITS)))
    if "mm_coords" not in raw and "N_mm" in raw and raw["N_mm"].item() == 0:
        raw.update(mm_coords=np.empty((0, 3)), mm_Q=np.empty(0))
    f = canonical_frame(_normalize_frame(raw, **{**UNITS, **units}), True)
    infer_species([f], None)
    for name in ["qm", "mm"]:
        for level in ["high", "low"]:
            g = f.get(name + "_grad_" + level)
            if g is not None and (
                g.shape != f[name + "_coords"].shape
                or not np.isfinite(g[f[name + "_type"] > 0]).all()
            ):
                raise ValueError(f"Invalid {name} gradient in {path}")
    h = hashlib.sha256()
    for k in ("qm_Z", "qm_coords", "mm_coords", "mm_Q", "mm_type"):
        h.update(str(f[k].shape).encode())
        h.update(f[k].tobytes())
    for key in ("system_id", "formal_charge", "multiplicity"):
        if key in meta:
            f[key] = np.array(meta[key])
    return f, dict(meta, path=str(path), geometry_id=h.hexdigest())


def describe(f, c):
    q = f["qm_coords"].astype(float)
    dist = np.linalg.norm(q[:, None] - q[None, :], axis=-1)
    upper = dist[np.triu_indices(len(q), 1)]
    out = dict(n_qm=len(q), n_mm=int(f["mm_type"].sum()))
    if len(upper):
        out["min_qm"] = float(upper.min())
        out["closest_pair"] = list(
            map(
                int,
                np.unravel_index(
                    np.argmin(np.where(np.eye(len(q)), np.inf, dist)), dist.shape
                ),
            )
        )
    valid = f["mm_type"] > 0
    m = f["mm_coords"][valid]
    charge = f["mm_Q"][valid]
    if len(m):
        phi = np.zeros(len(q))
        field = np.zeros_like(q)
        nearest = np.inf
        for i in range(0, len(m), 2048):
            dr = q[:, None] - m[None, i : i + 2048]
            r = np.linalg.norm(dr, axis=-1)
            nearest = min(nearest, r.min())
            inv = 1 / np.maximum(r, 1e-8)
            phi += inv @ charge[i : i + 2048]
            field += np.einsum("ijk,ij,j->ik", dr, inv**3, charge[i : i + 2048])
        out.update(
            min_qm_mm=float(nearest),
            max_abs_phi=float(abs(phi).max()),
            max_field=float(np.linalg.norm(field, axis=1).max()),
        )
    flags = []
    for p in c.get("pairs", []):
        a, b = p["atoms"]
        if min(a, b) < 0 or max(a, b) >= len(q) or a == b:
            raise ValueError("pairs require distinct zero-based QM rows")
        d = dist[a, b]
        out["distance_" + p["name"]] = float(d)
        if not p.get("min", 0) <= d <= p.get("max", np.inf):
            flags.append(p["name"])
    for k, value in c.get("minimum", {}).items():
        if k not in ("min_qm", "min_qm_mm"):
            raise ValueError("Unknown contact check " + k)
        if out.get(k, np.inf) < value:
            flags.append(k)
    if min(out.get("min_qm", np.inf), out.get("min_qm_mm", np.inf)) < 1e-6:
        flags.append("overlap")
    for level in ("low", "high"):
        key = "E_" + level
        if key in f:
            out[key] = float(f[key].item())
        for r in ("qm", "mm"):
            k = r + "_grad_" + level
            if k in f:
                out["max_" + k] = float(
                    np.linalg.norm(f[k][f[r + "_type"] > 0], axis=1).max(initial=0)
                )
    return dict(out, flags=flags)


def summarize(rows):
    keys = {k for row in rows for k, v in row.items() if isinstance(v, (int, float))}
    return {
        k: dict(
            zip(
                ("min", "median", "p95", "max"),
                np.percentile(
                    [r[k] for r in rows if k in r], [0, 50, 95, 100]
                ).tolist(),
            )
        )
        for k in sorted(keys)
    }


def profile(c):
    rows = []
    species = set()
    sequences = set()
    for path in files(c):
        f, meta = read_frame(path, c.get("units", {}))
        seq = tuple(map(int, f["qm_Z"]))
        sequences.add(seq)
        species.update(seq)
        rows.append({**meta, **describe(f, c)})
    return dict(
        units=UNITS,
        frames=len(rows),
        species=sorted(species),
        requires_flex=len(sequences) > 1,
        duplicates=len(rows) - len({r["geometry_id"] for r in rows}),
        windows=dict(Counter(r.get("window_id", "unknown") for r in rows)),
        flagged=sum(bool(r["flags"]) for r in rows),
        statistics=summarize(rows),
        rows=rows,
    )
