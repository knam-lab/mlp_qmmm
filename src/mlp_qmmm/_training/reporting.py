"""Training: reporting implementation."""
from __future__ import annotations

from mlp_qmmm.core.artifacts import atomic_bytes
from mlp_qmmm.core.metrics import unit_for
from pathlib import Path
from typing import Sequence
import csv
import sys
import time
import torch


def duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, sec = divmod(sec,3600)
    m, s = divmod(sec,60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class Progress:
    """Clean TTY progress; plain durable lines for scheduler logs and files."""
    def __init__(self, path: Path | None, cfg: dict):
        self.cfg = cfg
        self.live = bool(cfg["live_progress"]) and sys.stdout.isatty()
        self.fh = None
        self.pending = False
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = path.open("w", encoding="utf-8", buffering=1)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.clear()
        if self.fh:
            self.fh.close()

    def clear(self):
        if self.pending:
            print("\r\033[2K", end="", flush=True)
            self.pending = False

    def log(self, line=""):
        self.clear()
        print(line, flush=True)
        if self.fh:
            self.fh.write(line+"\n")

    def batch(self, epoch: int, epochs: int, stage: str, start: float):
        def update(i, total):
            if not self.live or (i % int(self.cfg["progress_every"]) and i != total):
                return
            fill = int(24*i/total)
            bar = "="*fill+"-"*(24-fill)
            elapsed = time.monotonic()-start
            print(f"\r\033[2KEpoch {epoch:04d}/{epochs:04d} | {stage:<9} [{bar}] {i:>5}/{total:<5} {duration(elapsed)}", end="", flush=True)
            self.pending = True
        return update

    def header(self, *, flex, device, species, params, split, energy, model):
        self.log("="*80)
        self.log(f"  MLP-QMMM  |  {'PACKED / FLEXIBLE' if flex else 'DENSE / STATIC'} TRAINER")
        self.log("="*80)
        self.log(f"  Model       : {model}")
        self.log(f"  Device      : {device}  |  Parameters: {params:,}")
        self.log(f"  Species (Z) : {species}")
        self.log(f"  Frames      : train {len(split['train']):,} | val {len(split['val']):,} | test {len(split['test']):,}")
        self.log(f"  Energy      : {energy['mode']} | {energy.get('method','legacy')} reference={energy['reference_eV']:.8g} eV | scale={energy['scale_eV']:.8g}")
        self.log(f"  Normalizer  : {energy['scope']} | monitor={self.cfg['monitor']} | AMP={self.cfg['amp']}")
        self.log("-"*80)

    def epoch(self, epoch, epochs, train, val, *, elapsed, eta, best, improved, bad, lr_next, sigmas):
        self.log(f"Epoch {epoch:04d}/{epochs:04d} | {duration(elapsed)} | ETA {duration(eta)} | LR {val['lr']:.3e} -> {lr_next:.3e} | {'BEST' if improved else f'wait {bad}'}")
        self.log(f"  Objective   train {train['total_loss']:.6g}   val {val['total_loss']:.6g}   val_unw {val['total_loss_unw']:.6g}   best {best:.6g}")
        self.log(f"  {'Target':<20} {'Train RMSE':>12} {'Val RMSE':>12}  {'Units':<16}")
        keys = self.cfg.get("print_keys") or list(val["rmse"])
        for k in keys:
            if k not in val["rmse"]:
                continue
            mul, unit = unit_for(k, self.cfg["print_units"])
            line = f"  {k:<20} {train['rmse'][k]*mul:12.5g} {val['rmse'][k]*mul:12.5g}  {unit:<16}"
            if self.cfg["print_detail"] == "full":
                line += f"  loss={val['loss'][k]:.3g} weight={val['weight'][k]:.3g}"
                if k in sigmas:
                    line += f" sigma={sigmas[k]:.3g}"
            self.log(line)
        if train["clip_hits"] or train["skipped_steps"]:
            self.log(f"  Gradient clipping: {train['clip_hits']}/{train['steps']} | AMP skipped: {train['skipped_steps']}")
        self.log("-"*80)


class CSVLog:
    def __init__(self, path: Path, keys: Sequence[str], uncertainty: bool):
        self.path, self.keys, self.uncertainty = path,list(keys),uncertainty
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["epoch","split","lr","total_loss","total_loss_unw"]
        for k in self.keys:
            cols += [f"loss_{k}",f"rmse_{k}",f"weight_{k}"]
        if uncertainty:
            cols += [f"sigma_{k}" for k in self.keys]
        cols += [f"count_{k}" for k in self.keys]+["lr_next","epoch_seconds","clip_hits","skipped_steps"]
        with path.open("w", newline="") as f:
            csv.writer(f).writerow(cols)

    def append(self, epoch, split, metrics, sigmas, lr_next, seconds):
        row = [epoch,split,metrics["lr"],metrics["total_loss"],metrics["total_loss_unw"]]
        for k in self.keys:
            row += [metrics["loss"][k],metrics["rmse"][k],metrics["weight"][k]]
        if self.uncertainty:
            row += [sigmas[k] for k in self.keys]
        row += [metrics["counts"][k] for k in self.keys]+[lr_next,seconds,metrics["clip_hits"],metrics["skipped_steps"]]
        with self.path.open("a",newline="") as f:
            csv.writer(f).writerow(row)


def export_script(model, path: Path, log: Progress) -> bool:
    model.eval()
    try:
        scripted = torch.jit.script(model)
        atomic_bytes(path, scripted.save)
        log.log(f"  TorchScript: {path}")
        return True
    except Exception as exc:
        log.log(f"  WARNING: TorchScript export failed: {type(exc).__name__}: {exc}")
        return False
