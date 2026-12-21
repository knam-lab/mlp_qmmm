"""Select distinct candidates across windows. No reference jobs are submitted."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .ensemble import score


def acquire(c):
    budget = c["budget"]
    limit = budget["limit"]
    used = budget["used"]
    reserve = budget["reserve"]
    count = c["count"]
    if (
        any(type(v) != int or v < 0 for v in [limit, used, reserve, count])
        or count < 1
        or count + used + reserve > limit
    ):
        raise ValueError(
            "Requested selection exceeds available reference budget or invalid counts"
        )
    excluded = set()
    for name in c.get("exclude_reports", []):
        previous = json.loads(Path(name).read_text())
        entries = previous["selected"] if "selected" in previous else previous["rows"]
        excluded.update(r["geometry_id"] for r in entries)
    report = score(c)
    groups = defaultdict(list)
    for row in report["rows"]:
        if row["flags"] or row["geometry_id"] in excluded:
            continue
        excluded.add(row["geometry_id"])
        groups[row.get("system_id", ""), row.get("window_id", "")].append(row)
    # Start each window at the most uncertain frame. Then combine disagreement
    # rank and distance from its already selected geometries/environments.
    pools = []
    for key, rows in sorted(groups.items()):
        keys = ["min_qm", "min_qm_mm", "max_field", "max_abs_phi"] + [
            "distance_" + p["name"] for p in c.get("pairs", [])
        ]
        x = np.array([[r.get(k, 0.0) for k in keys] for r in rows])
        x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
        u = np.array([r["qm_std_max"] for r in rows])
        pools.append((rows, x, u / (u.max() or 1.0), np.full(len(x), np.inf), u.max()))
    selected = []
    while pools and len(selected) < count:
        remaining = []
        for rows, x, u, d, priority in sorted(pools, key=lambda p: -p[-1]):
            if len(selected) == count:
                break
            score_values = (
                u if np.isinf(d).all() else 0.6 * u + 0.4 * d / max(d.max(), 1e-12)
            )
            i = int(np.argmax(score_values))
            selected.append(rows[i])
            np.minimum(d, np.linalg.norm(x - x[i], axis=1), out=d)
            u[i] = -10
            if u.max() >= 0:
                remaining.append((rows, x, u, d, priority))
        pools = remaining
    destination = Path(c["csv"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "system_id",
                "trajectory_id",
                "window_id",
                "frame_id",
                "md_step",
                "geometry_id",
                "path",
                "qm_std_max",
                "qm_row",
                "mm_std_max",
                "energy_std",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(selected)
    return dict(
        selected=selected,
        requested=count,
        actual=len(selected),
        budget=budget,
        flagged=sum(bool(r["flags"]) for r in report["rows"]),
        csv=str(destination),
    )
