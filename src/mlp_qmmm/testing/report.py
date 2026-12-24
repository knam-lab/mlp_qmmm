import time, math
from collections import defaultdict
from ..data.batching import batches, evaluate_batch


def evaluate(model, table, c, device, shift, split, size):
    indices = table.indices(split)
    if not indices:
        raise ValueError("No frames for split " + split)
    started = time.perf_counter()
    sums = defaultdict(lambda: defaultdict(float))
    worst = {}
    counts = defaultdict(int)
    for ids in batches(
        table,
        indices,
        size,
        c["model"]["architecture"].endswith("flex"),
        c["processing"]["pair_budget"],
    ):
        e = evaluate_batch(model, table, ids, c, device, shift)
        values = {k: x.detach().cpu().tolist() for k, x in e.items()}
        for j, i in enumerate(ids):
            r = table.meta[i]
            for group in [
                "overall",
                "system/" + r["system"],
                "window/" + r["system"] + "/" + r["window"],
                "split/" + r["split"],
            ]:
                counts[group] += 1
                for k, v in values.items():
                    sums[group][k] += v[j]
            for k, v in values.items():
                if not math.isfinite(v[j]):
                    raise ValueError("Nonfinite prediction for " + r["id"])
                if k not in worst or worst[k]["rmse"] < math.sqrt(v[j]):
                    worst[k] = dict(id=r["id"], rmse=math.sqrt(v[j]))
    return dict(
        frames_per_second=len(indices) / (time.perf_counter() - started),
        counts=dict(counts),
        rmse={
            g: {k: math.sqrt(v / counts[g]) for k, v in d.items()}
            for g, d in sums.items()
        },
        worst=worst,
        coverage=table.coverage(indices),
    )
