from collections import defaultdict
import numpy as np
import torch
from importlib import import_module
from ..contracts.models import reference
from ..losses.reduction import reduce_terms


def batches(table, indices, size, flex, budget=0, seed=None):
    rng = np.random.default_rng(seed)
    pool = defaultdict(list)
    costs = defaultdict(int)
    if seed is not None:
        indices = rng.permutation(indices)
    for i in indices:
        r = table.meta[i]
        key = (
            "packed"
            if flex
            else (r["topology"], tuple(r["state"]), r["nm"].bit_length())
        )
        cost = r["nq"] * (r["nq"] + r["nm"])
        if budget and cost > budget:
            raise ValueError("Single frame exceeds pair_budget: " + r["id"])
        if pool[key] and budget and costs[key] + cost > budget:
            yield pool.pop(key)
            costs[key] = 0
        pool[key].append(int(i))
        costs[key] += cost
        if len(pool[key]) >= size:
            yield pool.pop(key)
            costs[key] = 0
    yield from pool.values()


def evaluate_batch(model, table, ids, c, device, shift):
    spec = c["model"]
    flex = spec["architecture"].endswith("-flex")
    frames = [table[i] for i in ids]
    n = len(ids)
    nq = [len(f["qm_Z"]) for f in frames]
    nm = [len(f["mm_Q"]) for f in frames]

    def tensor(a, dtype=torch.float32):
        if str(device).startswith("cuda") and c["trainer"].get("pin_memory"):
            return (
                torch.as_tensor(a, dtype=dtype)
                .pin_memory()
                .to(device, non_blocking=True)
            )
        return torch.as_tensor(a, dtype=dtype, device=device)

    def collect(key):
        values = [f[key] for f in frames]
        if key == "energy":
            return tensor(np.array(values, dtype=float).reshape(n, 1) - shift)
        if flex:
            return tensor(np.concatenate(values))
        if key.startswith("mm_"):
            buf = np.zeros((n, max(nm), *values[0].shape[1:]), dtype="f4")
            for j, a in enumerate(values):
                buf[j, : len(a)] = a
            return tensor(buf)
        return tensor(np.stack(values))

    lut = np.full(119, -1)
    lut[spec["species"]] = np.arange(len(spec["species"]))
    x = collect("qm_coords")
    y = collect("mm_coords")
    q = collect("mm_Q")
    mask = collect("mm_type")
    ch = tensor(
        lut[(np.concatenate if flex else np.stack)([f["qm_Z"] for f in frames])],
        torch.long,
    )
    state = tensor([table.meta[i]["state"] for i in ids])
    state[:, 1] -= 1
    if c["trainer"]["name"] == "trainer-legacy" and c.get("legacy_options", {}).get(
        "center", True
    ):
        center = x.mean(1, keepdim=True)
        x = x - center
        y = y - center
    args = [x, ch, y, q, mask]
    if flex:
        qb = tensor(np.repeat(np.arange(n), nq), torch.long)
        mb = tensor(np.repeat(np.arange(n), nm), torch.long)
        out = import_module(reference(spec)[0]).packed(model, *args, qb, mb, state)
    else:
        out = model(*args, *([state] if "-v5-" in spec["architecture"] else []))
        qb = torch.arange(n, device=device)[:, None].expand(n, nq[0]).reshape(-1)
        mb = torch.arange(n, device=device)[:, None].expand(n, max(nm)).reshape(-1)
    return reduce_terms(c, collect, out, q, mask, qb, mb, n, model.training)
