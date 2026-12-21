"""Descriptive signals for a controller. Never change weights or thresholds."""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np


def diagnose(c):
    path = Path(c["run_dir"]) / "epoch_metrics.jsonl"
    last = c.get("last_epochs", 10)
    if type(last) != int or last < 1:
        raise ValueError("last_epochs must be a positive integer")
    history = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not history:
        raise ValueError("No completed epochs")
    rows = history[-last:]
    angles = defaultdict(list)
    for row in rows:
        for sample in row["tasks"]:
            for k, v in sample["cosines"].items():
                if v is not None:
                    angles[k].append(v)
    pairs = {
        k: dict(
            samples=len(v),
            median=float(np.median(v)),
            negative_fraction=float(np.mean(np.array(v) < 0)),
        )
        for k, v in angles.items()
    }
    drift = {
        k: v - rows[0]["validation_rmse"][k]
        for k, v in rows[-1]["validation_rmse"].items()
        if v is not None and rows[0]["validation_rmse"].get(k) is not None
    }
    clip = float(np.mean([r["clipping_fraction"] for r in rows]))
    actions = []
    if any(r["skipped"] for r in rows):
        actions.append("check_numerics_and_precision")
    if clip >= 0.8:
        actions.append("inspect_loss_scaling_and_preclip_norms")
    if any(v["samples"] >= 3 and v["negative_fraction"] > 0.7 for v in pairs.values()):
        actions.append("compare_fixed_task_weights_on_same_split")
    if not pairs:
        actions.append("task_cosines_unavailable")
    return dict(
        epochs=len(rows),
        best_monitor_epoch=min(history, key=lambda x: x["monitor"])["epoch"],
        mean_clipping_fraction=clip,
        validation_rmse_change=drift,
        task_cosines=pairs,
        suggestions=actions,
        production_approved=False,
    )
