from fnmatch import fnmatch


def freeze(model, patterns):
    for pattern in patterns:
        found = [p for k, p in model.named_parameters() if fnmatch(k, pattern)]
        if not found:
            raise ValueError("No matching parameters: " + pattern)
        for p in found:
            p.requires_grad_(False)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("All parameters frozen")


def parameter_groups(model, uncertainty, groups, lr):
    by_name = {k: p for k, p in model.named_parameters() if p.requires_grad}
    result = []
    for rule in groups:
        names = [k for k in by_name if fnmatch(k, rule["pattern"])]
        scale = float(rule["multiplier"])
        if not names or not 0 < scale <= 100:
            raise ValueError("Invalid LR group or overlapping pattern " + str(rule))
        result.append(
            dict(
                params=[by_name.pop(k) for k in names], lr=lr * scale, multiplier=scale
            )
        )
    rest = list(by_name.values()) + list(uncertainty.parameters())
    if rest:
        result.append(dict(params=rest, lr=lr, multiplier=1.0))
    return result
