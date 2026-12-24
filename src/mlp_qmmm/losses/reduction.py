"""Per-frame reduction. Validation and testing always return mean squared errors."""

import torch


def reduce_terms(c, collect, out, q, mask, qb, mb, n, training):
    def pointwise(key, diff):
        kind = c.get("loss_types", {}).get(key, "mse") if training else "mse"
        if kind == "mae":
            return diff.abs()
        if kind == "huber":
            return torch.nn.functional.smooth_l1_loss(
                diff, torch.zeros_like(diff), reduction="none"
            )
        return diff.square()

    # Each term reduces Cartesian components, then atoms, then frames.
    errors = {}
    for key in c["losses"]:
        target = collect(key)
        if key in out:
            pred = out[key]
        elif key == "qm_grad_high":
            pred = out["qm_grad"]
        elif key == "mm_grad_high":
            pred = out["mm_grad"]
        elif key == "mm_espgrad_high":
            pred = out["mm_grad"] / torch.where(
                q != 0, q, torch.ones_like(q)
            ).unsqueeze(-1)
        else:
            raise ValueError("Missing prediction " + key)
        if pred.shape != target.shape:
            raise ValueError(f"{key}: prediction {pred.shape}, target {target.shape}")
        diff = pred - target
        if key == "energy":
            errors[key] = pointwise(key, diff).flatten()
            continue
        mm = key.startswith("mm_")
        group = mb if mm else qb
        if mm:
            valid = mask > 0
            if "espgrad" in key and c["trainer"]["name"] != "trainer-legacy":
                valid = valid & (q != 0)
            diff = diff[valid]
            group = group[valid.flatten()]
        per = pointwise(key, diff).reshape(len(group), -1).mean(-1)
        if mm and c["trainer"]["name"] == "trainer-legacy" and diff.ndim == 2:
            per = per * diff.size(-1)
        count = torch.bincount(group, minlength=n)
        errors[key] = per.new_zeros(n).index_add(0, group, per) / count.clamp_min(1)
    return errors
