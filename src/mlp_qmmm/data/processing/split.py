from collections import defaultdict
import numpy as np


def assign(rows, p, legacy=False):
    if legacy:
        import torch

        n = len(rows)
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(p["seed"])
        ).tolist()
        nt, nv = max(1, round(0.1 * n)), max(1, round(0.2 * n))
        if n <= nt + nv:
            raise ValueError("Legacy replay requires at least three frames")
        for rank, i in enumerate(order):
            rows[i]["split"] = (
                "train" if rank < n - nt - nv else "val" if rank < n - nt else "test"
            )
        return
    groups = defaultdict(list)
    for r in rows:
        key = {
            "random": r["parent"],
            "window": (r["system"], r["window"]),
            "system": r["system"],
        }[p["split"]]
        if p["split"] == "window" and not r["window"]:
            raise ValueError("window split needs window_id")
        groups[key].append(r)
    n = len(groups)
    order = np.random.default_rng(p["seed"]).permutation(n)
    nt = max(1, round(n * 0.1)) if n >= 3 else 0
    nv = max(1, round(n * 0.2)) if n >= 2 else 0
    for j, group in enumerate(groups.values()):
        split = "test" if order[j] < nt else "val" if order[j] < nt + nv else "train"
        for r in group:
            r["split"] = split
    for system in set(r["system"] for r in rows):
        subset = [r for r in rows if r["system"] == system and r["split"] == "train"]
        if not subset:
            continue
        for opt in ("energy", "grad", "de"):
            if not p[opt + "_outlier"]:
                continue
            vals = [r[opt] for r in subset]
            if None in vals:
                raise ValueError(opt + " filter lacks labels in " + system)
            lo, hi = np.percentile(vals, [25, 75])
            margin = p["fence"] * (hi - lo)
            if len(vals) < 4 or hi == lo:
                continue
            for r in subset:
                if not lo - margin <= r[opt] <= hi + margin:
                    r["split"] = "rejected"
                    r.setdefault("reasons", []).append(opt)
