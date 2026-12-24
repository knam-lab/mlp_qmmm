"""Explicit static epoch loop. The batch provider owns layout-specific collation."""

import time
from ..data.batching import batches, evaluate_batch
from ..losses.objective import objective
from .common import initialize, update, finish


def fit(ctx):
    initialize(ctx)
    cfg = ctx.config
    trainer = cfg["trainer"]
    processing = cfg["processing"]
    indices = ctx.table.indices("train")
    for epoch in range(ctx.first, trainer["epochs"] + 1):
        started = time.perf_counter()
        ctx.model.train()
        ctx.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        pending = 0
        groups = batches(
            ctx.table,
            indices,
            trainer["batch_size"],
            flex=False,
            budget=processing["pair_budget"],
            seed=processing["seed"] + epoch,
        )
        for j, ids in enumerate(groups, 1):
            errors = evaluate_batch(
                ctx.model, ctx.table, ids, cfg, ctx.device, ctx.shift
            )
            loss = objective(errors, cfg, ctx.clock["lr"], ctx.uncertainty)
            (loss * len(ids)).backward()
            pending += len(ids)
            total += loss.detach().item() * len(ids)
            if j % trainer["accumulate"] == 0:
                norm = update(ctx, pending)
                pending = 0
        if pending:
            norm = update(ctx, pending)
        if finish(ctx, epoch, total / len(indices), norm, started, flex=False):
            break
    return epoch if ctx.first <= trainer["epochs"] else ctx.first - 1
