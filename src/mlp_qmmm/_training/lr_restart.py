"""Validation-triggered exponential decay and learning-rate reheating policy.

Kept independent of torch so the controller can be tested without a model.
"""
from __future__ import annotations
import math

DEFAULTS = dict(factor=.99, min_lr=1e-6, restart_lr=None,
                patience=15, threshold=0., max_restarts=3)


def resolve_restart_options(options: dict, start_lr: float) -> dict:
    """Resolve and validate the schedule settings; null restart_lr uses optim.lr."""
    if not isinstance(options, dict):
        raise ValueError("optim.exponential_restart must be a mapping")
    p = {**DEFAULTS, **options}
    if p.keys() != DEFAULTS.keys():
        raise ValueError("Unknown optim.exponential_restart option")
    if p["restart_lr"] is None:
        p["restart_lr"] = start_lr
    for k in ("factor", "min_lr", "restart_lr", "threshold"):
        if isinstance(p[k], bool) or not isinstance(p[k], (float, int)) or not math.isfinite(float(p[k])):
            raise ValueError(f"optim.exponential_restart.{k} must be a finite number")
        p[k] = float(p[k])
    if not 0 < p["factor"] < 1:
        raise ValueError("exponential_restart.factor must be between 0 and 1 (exclusive)")
    if not 0 <= p["min_lr"] <= start_lr or not p["min_lr"] < p["restart_lr"]:
        raise ValueError("Require 0 <= min_lr <= optim.lr and restart_lr > min_lr")
    if p["threshold"] < 0:
        raise ValueError("exponential_restart.threshold must be nonnegative")
    if type(p["patience"]) is not int or p["patience"] < 1:
        raise ValueError("exponential_restart.patience must be a positive integer")
    if type(p["max_restarts"]) is not int or p["max_restarts"] < 0:
        raise ValueError("exponential_restart.max_restarts must be a nonnegative integer")
    return p


class RestartPolicy:
    """Reset the LR after insufficient progress against a global significant best.

    The strict absolute BEST checkpoint is managed separately by the trainer.
    Only the wait counter resets on reheating; the global reference is retained.
    """
    def __init__(self, options: dict):
        self.options = dict(options)
        self.restart_lr = float(options["restart_lr"])
        self.best = math.inf
        self.bad = 0
        self.restarts = 0

    @property
    def can_restart(self) -> bool:
        return self.restarts < self.options["max_restarts"]

    def step(self, monitor: float, lr: float) -> tuple[float, bool]:
        if not math.isfinite(monitor):
            raise ValueError("Nonfinite validation monitor")
        if monitor < self.best - self.options["threshold"]:
            self.best, self.bad = float(monitor), 0
        else:
            self.bad += 1
        if self.can_restart and self.bad >= self.options["patience"] and self.restart_lr > lr:
            self.restarts += 1
            self.bad = 0
            return self.restart_lr, True
        return max(self.options["min_lr"], lr * self.options["factor"]), False

    def state_dict(self) -> dict:
        return {"best": self.best, "bad": self.bad, "restarts": self.restarts}

    def load_state_dict(self, state: dict) -> None:
        self.best = float(state["best"])
        self.bad = int(state["bad"])
        self.restarts = int(state["restarts"])
