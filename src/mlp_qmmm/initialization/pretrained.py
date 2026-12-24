from pathlib import Path
import torch
from ..artifacts.io import select


def load(model, c):
    opts = c["initialization"]
    p = Path(opts["checkpoint"])
    s = (
        select(p)[1]
        if p.is_dir()
        else torch.load(p, map_location="cpu", weights_only=True)
    )
    if (
        s.get(
            "species",
            s.get("cfg", {}).get("trainer", {}).get("species", c["model"]["species"]),
        )
        != c["model"]["species"]
    ):
        raise ValueError("Species order mismatch")
    state = s.get("model_state", s)
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    if not ok:
        raise ValueError("No compatible weights")
    report = {
        "skipped": sorted(set(state) - set(ok)),
        "missing": sorted(set(own) - set(ok)),
    }
    if any(report.values()) and not opts["allow_partial"]:
        raise ValueError(report)
    model.load_state_dict(ok, strict=False)
    return report
