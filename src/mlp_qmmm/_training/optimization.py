"""Training: optimization implementation."""
from __future__ import annotations

from mlp_qmmm._training.losses import EpochMetrics, LossEngine
from mlp_qmmm._training.lr_restart import RestartPolicy, resolve_restart_options
from mlp_qmmm.core.geometry import prepare_batch
from typing import Any
import math
import torch


class Scheduler:
    def __init__(self, optimizer, cfg: dict, steps_per_epoch: int):
        self.opt = optimizer
        o = cfg["optim"]
        self.kind = o["schedule"]
        self.impl = None
        self.min_lr = 0.
        self.mix = None
        self.restart = None
        self.start_lr = float(o["lr"])
        if self.kind == "exponential_restart":
            self.restart = RestartPolicy(resolve_restart_options(o["exponential_restart"], self.start_lr))
        elif self.kind == "warmup_cosine":
            import math
            n=int(o.get("warmup_epochs",5))
            total=int(cfg["trainer"]["epochs"])
            floor=o.get("min_lr",1e-6)/self.start_lr
            def factor(i):
                if i<n:
                    return (i+1)/n
                return floor+(1-floor)*.5*(1+math.cos(math.pi*(i-n+1)/(total-n)))
            self.impl=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
        elif self.kind == "onecycle":
            self.impl = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=float(o.get("max_lr", self.start_lr*5)),
                epochs=int(cfg["trainer"]["epochs"]), steps_per_epoch=steps_per_epoch,
                pct_start=float(o.get("pct_start", .3)), div_factor=float(o.get("div_factor",25)),
                final_div_factor=float(o.get("final_div_factor",1e4)),
                anneal_strategy=str(o.get("anneal", "cos")))
            self.start_lr = float(optimizer.param_groups[0]["lr"])
        elif self.kind == "plateau":
            p = o["plateau"]
            self.impl = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=float(p["factor"]), patience=int(p["patience"]), min_lr=float(p["min_lr"]), threshold=float(p["threshold"]))
        elif self.kind in ("exponential", "mixed"):
            p = o[self.kind]
            self.min_lr = float(p["min_lr"])
            self.impl = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=float(p["factor"] if self.kind == "exponential" else p["exp_factor"]))
            if self.kind == "mixed":
                self.mix = {**p, "best": float("inf"), "bad": 0, "cooldown_left": 0}
                if int(p["patience"]) < 1 or not 0 < float(p["plat_factor"]) < 1:
                    raise ValueError("Invalid mixed scheduler patience/plat_factor")

    @property
    def lr(self) -> float:
        return float(self.opt.param_groups[0]["lr"])

    def batch_step(self):
        if self.kind == "onecycle":
            self.impl.step()

    def epoch_step(self, monitor: float) -> bool:
        if self.restart is not None:
            old_lr = self.lr
            new_lr, restarted = self.restart.step(monitor, old_lr)
            for group in self.opt.param_groups:
                group["lr"] = group["lr"] * (new_lr / old_lr) if old_lr > 0 else new_lr
            self.opt.param_groups[0]["lr"] = new_lr
            if restarted:
                self.start_lr = new_lr
            return restarted
        if self.kind in ("none", "onecycle"):
            return False
        if self.kind == "plateau":
            self.impl.step(monitor)
            return False
        self.impl.step()
        reduced = False
        if self.mix is not None:
            m = self.mix
            if m["best"]-monitor >= float(m["threshold"]):
                m.update(best=monitor, bad=0, cooldown_left=0)
            elif m["cooldown_left"] > 0:
                m["cooldown_left"] -= 1
            else:
                m["bad"] += 1
                if m["bad"] >= int(m["patience"]):
                    for g in self.opt.param_groups:
                        g["lr"] *= float(m["plat_factor"])
                    m.update(bad=0, cooldown_left=int(m["cooldown"]))
                    reduced = True
        for g in self.opt.param_groups:
            g["lr"] = max(self.min_lr, g["lr"])
        return reduced

    def state_dict(self) -> dict:
        state = {"kind": self.kind, "state": self.impl.state_dict() if self.impl else None,
                 "mix": self.mix, "start_lr": self.start_lr}
        if self.restart is not None:
            state["restart"] = self.restart.state_dict()
        return state

    def load_state_dict(self, state):
        if state["kind"] != self.kind:
            raise ValueError("Checkpoint scheduler differs from current scheduler")
        if self.impl is not None:
            self.impl.load_state_dict(state["state"])
        self.mix = state["mix"]
        self.start_lr = float(state["start_lr"])
        if self.restart is not None:
            self.restart.load_state_dict(state["restart"])


def precision_settings(requested: str, device: torch.device) -> tuple[str, torch.dtype, Any]:
    mode = requested
    if mode != "off" and device.type != "cuda":
        raise ValueError("AMP requested on a non-CUDA device; set trainer.amp=off")
    if mode == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected CUDA device does not support BF16")
    dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    return mode, dtype, torch.amp.GradScaler("cuda", enabled=mode == "fp16")


def run_epoch(loader, model, engine: LossEngine, device: torch.device, *,
              input_keys: list[str], center: bool, rotate: bool,
              amp: str, amp_dtype: torch.dtype, scaler,
              optimizer=None, scheduler: Scheduler, grad_clip: float,
              progress=None, require_observations=True) -> dict:
    training = optimizer is not None
    model.train(training)
    if engine.mtl is not None:
        engine.mtl.train(training)
    acc = EpochMetrics(list(engine.criteria), device)
    clip_hits = torch.zeros((), dtype=torch.long, device=device)
    last_norm = None
    grad_norms=[]
    skipped_steps = 0
    params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad] if training else []
    kwargs = {}
    if getattr(model, "supports_optional_mm_esp", False):
        kwargs["compute_mm_esp"] = "mm_esp" in engine.criteria
    from .spatial import Diagnostics, balance
    opts = engine.cfg["trainer"]
    engine.monitor = Diagnostics() if engine.spatial and opts["spatial_metrics"] and not training else None
    adaptive = training and engine.spatial and opts["adaptive_balance"]
    interval = opts.get("gradient_norm_interval",0)
    norm_records = []
    for i, cpu_batch in enumerate(loader, 1):
        record = training and engine.spatial and interval and (i-1)%interval==0
        engine.track = adaptive or record
        if training:
            optimizer.zero_grad(set_to_none=True)
        batch = prepare_batch(cpu_batch, device, center=center, rotate=rotate)
        lr = scheduler.lr
        # Even evaluation needs first-order coordinate autograd. Never use inference_mode.
        with torch.enable_grad():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp != "off"):
                pred = model(*[batch[k] for k in input_keys], **kwargs)
            if not isinstance(pred, dict):
                raise TypeError("Model must return a dictionary of predictions")
            loss, stats, weights = engine(pred, batch, lr)
            if training:
                if engine.track:
                    cosines={}
                    adjusted, norms = balance(engine.terms, [p for p in model.parameters() if p.requires_grad],adaptive,record,cosines)
                    if adaptive:
                        loss = adjusted
                    if record:
                        norm_records.append({"batch":i,"norms":norms,"cosines":cosines})
                    engine.terms.clear()
                if getattr(engine,"scans",None) is not None:
                    loss = loss + engine.scans.loss(model, device)
                if not loss.requires_grad:
                    raise RuntimeError("Loss has no parameter gradient; check supervised heads")
                # Loss/metric reduction remains FP32 outside autocast.
                if amp == "fp16":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                last_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip if grad_clip > 0 else float("inf"), error_if_nonfinite=amp != "fp16")
                grad_norms.append(last_norm.detach())
                if grad_clip > 0:
                    clip_hits += (last_norm > grad_clip).to(torch.long)
                if amp == "fp16":
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    did_step = scaler.get_scale() >= old_scale
                    skipped_steps += int(not did_step)
                else:
                    optimizer.step()
                    did_step = True
                if did_step:
                    scheduler.batch_step()
        acc.add(loss, stats, weights, lr)
        if progress is not None:
            progress(i, len(loader))
    metrics = acc.finish(require_observations=require_observations)
    if not math.isfinite(metrics["total_loss"]) or not math.isfinite(metrics["total_loss_unw"]) or any(not math.isfinite(metrics["rmse"][k]) for k,c in metrics["counts"].items() if c):
        raise FloatingPointError("Nonfinite loss or metric; check data, learning rate, AMP and model singularities")
    metrics.update(batches=len(grad_norms),clip_hits=int(clip_hits.cpu()), last_grad_norm=float(last_norm.detach().cpu()) if last_norm is not None else None, skipped_steps=skipped_steps)
    if engine.monitor is not None:
        metrics["spatial"] = engine.monitor.finish()
    if grad_norms:
        norms=torch.stack(grad_norms).float()
        norms=norms[torch.isfinite(norms)]
        if norms.numel():
            metrics["preclip"] = dict(zip(("mean","max"),torch.stack([norms.mean(),norms.max()]).tolist()))
    metrics["gradient_norms"] = norm_records
    return metrics
