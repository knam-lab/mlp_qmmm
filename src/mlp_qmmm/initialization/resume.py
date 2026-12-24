import torch
from ..artifacts.io import select


def restore(ctx):
    path, s = select(ctx.root, "latest")
    print("Resuming", path)
    ctx.model.load_state_dict(s["model_state"])
    ctx.optimizer.load_state_dict(s["optimizer"])
    ctx.uncertainty.load_state_dict(s["uncertainty"])
    torch.set_rng_state(s["rng"])
    if s["cuda_rng"]:
        torch.cuda.set_rng_state_all(s["cuda_rng"])
    # Rebuild the journal up to the recovered epoch after a failed write.
    import json
    from ..artifacts.io import atomic

    journal = ctx.root / "metrics.jsonl"
    if journal.exists():
        history = []
        for line in journal.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["epoch"] <= s["epoch"]:
                history.append(line + "\n")
        atomic(journal, lambda f: f.write("".join(history).encode()))
    ctx.clock = s["clock"]
    ctx.step = s["step"]
    ctx.first = s["epoch"] + 1
