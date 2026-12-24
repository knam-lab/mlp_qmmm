import math
import torch
import numpy as np


def check(c, table):
    keys = c["losses"]
    m = c["model"]
    v5 = "-v5-" in m["architecture"]
    allowed = {"energy", "qm_grad_high", "mm_grad_high", "mm_espgrad_high"}
    if not v5:
        allowed.add("mm_esp")
    if v5 and m["charge"] == "learned":
        allowed.add("qm_Q")
    if (
        not keys
        or set(keys) - allowed
        or any(
            not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0
            for w in keys.values()
        )
    ):
        raise ValueError("Use positive loss weights from " + str(sorted(allowed)))
    if c["processing"]["energy_mode"] == "delta" and set(keys) != {"energy"}:
        raise ValueError(
            "Delta mode accepts energy only. High gradients cannot label a delta surface."
        )
    if "energy" not in keys and c["processing"]["energy_mode"] == "high_demean":
        raise ValueError("Gradient-only training requires energy_mode: high")
    train = table.indices("train")
    if not train or not table.indices("val"):
        raise ValueError("Training and validation need distinct groups")
    species = set()
    for i in table.indices("all"):
        f = table[i]
        r = table.meta[i]
        if r["split"] == "train":
            species.update(map(int, f["qm_Z"]))
        for k in keys:
            if k not in f:
                raise ValueError(f"{r['system']} {r['id']}: missing {k}")
            if k.startswith("mm_") and not np.any(
                (f["mm_type"] > 0) & ((f["mm_Q"] != 0) if "espgrad" in k else True)
            ):
                raise ValueError("No active labels for " + k + " in " + r["id"])
    if not m["species"]:
        m["species"] = sorted(species)
    if len(set(m["species"])) != len(m["species"]) or not all(
        1 <= z <= 118 for z in m["species"]
    ):
        raise ValueError("Invalid species")
    for i in table.indices("all"):
        if set(table[i]["qm_Z"]) - set(m["species"]):
            raise ValueError("Unknown species in " + table.meta[i]["id"])
    return (
        float(np.mean([table.meta[i]["energy"] for i in train]))
        if c["processing"]["energy_mode"] == "high_demean"
        else 0.0
    )


def weights(c, lr):
    w = c["weight_schedule"]
    e = w["w_ene"]
    r = max(0.0, min(1.0, lr / c["optim"]["lr"]))
    return {
        k: v
        * (
            (e + (w["w_grad_max"] - e) * r if "grad" in k else e)
            if w["enabled"]
            else 1.0
        )
        for k, v in c["losses"].items()
    }


def objective(errors, c, lr, uncertainty):
    w = weights(c, lr)
    terms = []
    for k, err in errors.items():
        value = err.mean() * w[k]
        if k in uncertainty:
            value = 0.5 * (value * torch.exp(-uncertainty[k]) + uncertainty[k])
        terms.append(value)
    return sum(terms)
