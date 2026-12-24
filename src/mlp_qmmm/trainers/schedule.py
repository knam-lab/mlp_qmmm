def advance(clock, metric, o, patience):
    improved = clock["best"] is None or metric < clock["best"]
    if improved:
        clock.update(best=metric, early=0, stale=0)
    else:
        clock["early"] += 1
        clock["stale"] += 1
    lr = clock["lr"]
    next_lr = lr
    if o["schedule"] != "constant":
        next_lr = max(o["min_lr"], lr * o["factor"])
    restart = (
        o["schedule"] == "exponential_restart"
        and clock["stale"] >= o["restart_patience"]
        and clock["restarts"] < o["max_restarts"]
        and lr < o["lr"]
    )
    if restart:
        next_lr = o["lr"]
        clock["restarts"] += 1
        clock["stale"] = 0
        if o["reset_patience_on_restart"]:
            clock["early"] = 0
    clock["lr"] = next_lr
    return improved, clock["early"] >= patience
