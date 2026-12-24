import torch, time, json, math
from ..contracts.models import build
from ..artifacts.io import commit, save
from ..initialization import pretrained, resume, finetune
from ..data.batching import batches, evaluate_batch
from ..losses.objective import weights, objective
from .schedule import advance


def initialize(ctx):
    c = ctx.config
    opts = c["initialization"]
    o = c["optim"]
    t = c["trainer"]
    ctx.model = build(c["model"]).to(ctx.device)
    if opts["mode"] in ("finetune", "pretrained"):
        save(ctx.root / "transfer.json", pretrained.load(ctx.model, c))
    if opts["freeze"]:
        finetune.freeze(ctx.model, opts["freeze"])
    ctx.uncertainty = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(torch.zeros((), device=ctx.device)) for k in c["losses"]}
        if t["uncertainty"]
        else {}
    )
    ctx.params = [p for p in ctx.model.parameters() if p.requires_grad] + list(
        ctx.uncertainty.parameters()
    )
    groups = finetune.parameter_groups(
        ctx.model, ctx.uncertainty, opts["lr_groups"], o["lr"]
    )
    ctx.optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[
        o["algorithm"]
    ](groups, lr=o["lr"], weight_decay=o["weight_decay"])
    ctx.clock = dict(best=None, early=0, restarts=0, stale=0, lr=o["lr"])
    ctx.first = 1
    ctx.step = 0
    if opts["mode"] == "resume":
        resume.restore(ctx)
    else:
        # Preflight uses a disposable model and does not consume the training RNG.
        import copy

        with torch.random.fork_rng(devices=[] if ctx.device == "cpu" else None):
            probe = copy.deepcopy(ctx.model)
            errors = evaluate_batch(
                probe,
                ctx.table,
                ctx.table.indices("train")[:1],
                c,
                ctx.device,
                ctx.shift,
            )
            objective(errors, c, o["lr"], {}).backward()
            if not all(torch.isfinite(v).all() for v in errors.values()) or any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in probe.parameters()
            ):
                raise ValueError("Nonfinite derivative preflight")
            del errors, probe
        snapshot(ctx, 0, False)


def snapshot(ctx, epoch, improved):
    commit(
        ctx.root,
        dict(
            epoch=epoch,
            step=ctx.step,
            clock=ctx.clock,
            model_state=ctx.model.state_dict(),
            species=ctx.config["model"]["species"],
            fingerprint=ctx.table.fingerprint,
            optimizer=ctx.optimizer.state_dict(),
            uncertainty=ctx.uncertainty.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all()
            if ctx.device.startswith("cuda")
            else [],
        ),
        improved,
    )


def update(ctx, count):
    for p in ctx.params:
        if p.grad is not None:
            p.grad.div_(count)
    norm = torch.nn.utils.clip_grad_norm_(
        ctx.params, ctx.config["trainer"]["grad_clip"], error_if_nonfinite=True
    )
    ctx.optimizer.step()
    ctx.step += 1
    ctx.optimizer.zero_grad(set_to_none=True)
    return float(norm)


def finish(ctx, epoch, train_loss, norm, started, flex):
    train_seconds = time.perf_counter() - started
    ctx.model.eval()
    c = ctx.config
    t = c["trainer"]
    p = c["processing"]
    ids = ctx.table.indices("val")
    totals = {k: 0.0 for k in c["losses"]}
    for group in batches(ctx.table, ids, t["batch_size"], flex, p["pair_budget"]):
        for k, v in evaluate_batch(
            ctx.model, ctx.table, group, c, ctx.device, ctx.shift
        ).items():
            totals[k] += v.detach().sum().item() / len(ids)
    metric = sum(totals.values())
    if not math.isfinite(metric):
        raise ValueError("Nonfinite validation error")
    lr = ctx.clock["lr"]
    improved, stop = advance(
        ctx.clock, metric, c["optim"], t["early_stopping"]["patience"]
    )
    for g in ctx.optimizer.param_groups:
        g["lr"] = ctx.clock["lr"] * g.get("multiplier", 1.0)
    record = dict(
        epoch=epoch,
        step=ctx.step,
        weighted_train=train_loss,
        train_frames_s=len(ctx.table.indices("train")) / train_seconds,
        train_seconds=train_seconds,
        validation_seconds=time.perf_counter() - started - train_seconds,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(ctx.device)
        if ctx.device.startswith("cuda")
        else None,
        val_unw=metric,
        val_rmse={k: math.sqrt(x) for k, x in totals.items()},
        lr_used=lr,
        weights=weights(c, lr),
        last_grad_norm=norm,
        seconds=time.perf_counter() - started,
        improved=improved,
        **ctx.clock,
    )
    snapshot(ctx, epoch, improved)
    with (ctx.root / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    return stop or (ctx.limit is not None and epoch >= ctx.limit)
