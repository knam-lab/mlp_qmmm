import numpy as np
from .legacy import run
from ..data.bridge import frames
from ..contracts.models import bound_config


def fit(ctx):
    c = ctx.config
    t = c["trainer"]
    p = c["processing"]
    if len(set((r["topology"], tuple(r["state"])) for r in ctx.table.meta)) != 1:
        raise ValueError("Legacy replay requires a single topology and state")
    if any(p[k] for k in ("energy_outlier", "grad_outlier", "de_outlier")):
        raise ValueError("Use prefiltered ordered frames for legacy replay")
    rows = []
    maximum = max(r["nm"] for r in ctx.table.meta)
    for i in range(len(ctx.table)):
        row = ctx.table[i]
        keep = {}
        for k in ["qm_Z", "qm_coords", "mm_Q", "mm_type", "mm_coords", *c["losses"]]:
            v = row[k]
            if k.startswith("mm_"):
                v = np.pad(v, [(0, maximum - len(v))] + [(0, 0)] * (v.ndim - 1))
            if k == "energy":
                v = v - ctx.shift
            keep[k] = v
        rows.append(keep)
    extra = c.get("legacy_options", {})
    unknown = set(extra) - set(
        "center rot_aug test_rot_eval val_rot_eval mm_equal_frame_weight goal_stop early_stop_min_delta num_workers pin_memory persistent_workers".split()
    )
    if unknown:
        raise ValueError("Unsupported legacy options: " + str(unknown))
    extra = dict(extra)
    extra.setdefault("pin_memory", t["pin_memory"])
    conf = dict(
        adapter="legacy_table",
        input="RAM",
        model=bound_config(c["model"]),
        trainer=dict(
            **extra,
            seed=p["seed"],
            device=ctx.device,
            out_dir=str(ctx.root),
            save_path=str(ctx.root / "best.pt"),
            species=c["model"]["species"],
            epochs=t["epochs"],
            batch_size=t["batch_size"],
            grad_clip=t["grad_clip"],
            early_stop_patience=t["early_stopping"]["patience"],
            save_progress=True,
        ),
        optim=c["optim"],
        losses={
            k: dict(type=c["loss_types"].get(k, "mse"), weight=v)
            for k, v in c["losses"].items()
        },
        weight_schedule=c["weight_schedule"],
        weighting={"uncertainty": t["uncertainty"]},
    )
    token = frames.set(rows)
    try:
        run(conf)
    finally:
        frames.reset(token)
    return t["epochs"]
