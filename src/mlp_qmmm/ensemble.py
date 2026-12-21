"""Sequential fitting, paired comparisons and empirical uncertainty calibration."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .core.artifacts import write_json
from .core.normalization import raw_energy
from .profiling import describe, files, read_frame
from .validation import Predictor


def fit(c):
    from .api import train

    seeds = c.get("seeds", [42, 123, 456, 789])
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Choose at least two distinct initialization seeds")
    root = Path(c["out_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    members = []
    expected = None
    for i, seed in enumerate(seeds):
        cfg = deepcopy(c["training"])
        t = cfg["trainer"]
        if any(
            t.get(k)
            for k in ["save_path", "progress_txt", "resume_from", "cleanup_only"]
        ):
            raise ValueError(
                "Use per-member default artifacts and fresh or pretrained fits"
            )
        folder = root / f"member_{i:03}"
        t.update(out_dir=str(folder), init_seed=seed, overwrite=False)
        train(cfg)
        meta = json.loads((folder / "run.json").read_text())
        fingerprint = meta["data_sha256"], meta["split_indices"]
        if expected is not None and expected != fingerprint:
            raise ValueError("Member data or partitions differ")
        expected = fingerprint
        members.append(str(folder))
        write_json(
            root / "ensemble.json",
            dict(
                runs=members,
                seeds=seeds,
                complete=len(members) == len(seeds),
                data_sha256=expected[0],
                split_indices=expected[1],
            ),
        )
    return dict(runs=members, manifest=str(root / "ensemble.json"))


def score(c, compare=False):
    runs = c["runs"]
    if isinstance(runs, str):
        manifest = json.loads(Path(runs).read_text())
        if not manifest["complete"]:
            raise ValueError("Incomplete ensemble")
        runs = manifest["runs"]
    if len({Path(x).resolve() for x in runs}) != len(runs) or not runs:
        raise ValueError("Provide distinct training directories")
    models = [Predictor(path, c.get("device", "cpu")) for path in runs]
    if not compare:
        from ._training.transfer import digest

        if len({digest(p.path) for p in models}) != len(models):
            raise ValueError("Duplicate weight artifacts cannot estimate uncertainty")
    level = models[0].level
    if any(p.level != level for p in models):
        raise ValueError("Different energy targets")
    if len(models) < 2 and not compare:
        raise ValueError("Disagreement requires multiple members")
    rows = []
    errors = [[] for p in models]
    for path in files(c):
        f, meta = read_frame(path, c.get("units", {}))
        row = {**meta, **describe(f, c)}
        if row["flags"] and not compare:
            rows.append(row)
            continue
        results = [p(f) for p in models]
        energies, q, m = map(np.array, zip(*results))
        spread = np.linalg.norm(q.std(0), axis=1)
        row.update(
            energy=float(energies.mean()),
            energy_std=float(energies.std()),
            qm_std_max=float(spread.max()),
            qm_row=int(spread.argmax()),
            mm_std_max=float(np.linalg.norm(m.std(0), axis=1).max(initial=0)),
        )
        if level == "diff":
            ref = (
                f["qm_grad_high"] - f["qm_grad_low"]
                if {"qm_grad_high", "qm_grad_low"} <= f.keys()
                else None
            )
        else:
            ref = f.get("qm_grad_" + level)
        if ref is not None:
            row["qm_error_max"] = float(np.linalg.norm(q.mean(0) - ref, axis=1).max())
        if compare:
            if ref is None:
                raise ValueError("Comparison needs labeled QM gradients")
            energy = raw_energy(f, level)
            for err, e, g in zip(errors, energies, q):
                err.append(
                    [
                        e - energy,
                        np.mean((g - ref) ** 2),
                        np.linalg.norm(g - ref, axis=1).max(),
                    ]
                )
        rows.append(row)
    report = dict(runs=runs, level=level, rows=rows, production_approved=False)
    if compare:
        report["metrics"] = {}
        for run, err in zip(runs, errors):
            de, mse, peak = np.asarray(err).T
            report["metrics"][run] = dict(
                energy_rmse=np.sqrt(np.mean(de**2)),
                energy_bias=de.mean(),
                qm_component_rmse=np.sqrt(mse.mean()),
                qm_max=peak.max(),
                qm_p95=np.percentile(peak, 95),
            )
    return report


def calibrate(c):
    rows = score(c)["rows"]
    if any("qm_error_max" not in r for r in rows):
        raise ValueError("Use independent labeled frames without pair filtering")
    threshold = float(c["error_threshold"])
    edges = np.array(c["edges"], float)
    if (
        threshold <= 0
        or not np.isfinite(threshold)
        or not len(edges)
        or not np.isfinite(edges).all()
        or edges[0] <= 0
        or (np.diff(edges) <= 0).any()
    ):
        raise ValueError("Specify positive threshold and increasing bin edges")
    groups = []
    for i in range(len(edges) + 1):
        a = [
            r["qm_error_max"]
            for r in rows
            if np.searchsorted(edges, r["qm_std_max"], side="right") == i
        ]
        groups.append(
            dict(
                count=len(a),
                p95=float(np.percentile(a, 95)) if a else None,
                exceedance=float(np.mean(np.array(a) > threshold)) if a else None,
            )
        )
    return dict(
        edges=edges.tolist(),
        error_threshold=threshold,
        bins=groups,
        units="eV/angstrom",
    )
