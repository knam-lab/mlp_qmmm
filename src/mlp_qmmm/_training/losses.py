"""Training: losses implementation."""
from __future__ import annotations

from fnmatch import fnmatch
from . import spatial
from mlp_qmmm.core.contracts import ENERGY_NAMES, prediction_key, region_key
from mlp_qmmm.core.metrics import choose_mask, make_loss, normalize_shapes, reduce_stats
from torch import Tensor
from torch import nn
from typing import Sequence
import math
import numpy as np
import torch


def atom_tail(raw, mask, batch, k):
    """Mean of the k largest valid atom losses per frame, then equal frame mean."""
    count = mask.sum(-1)
    score = torch.where(mask, raw, 0.).sum(-1) / count.clamp_min(1)
    score = score.masked_fill(count == 0, -1.)
    if "num_graphs" in batch:
        ids = torch.arange(batch["num_graphs"], device=score.device)
        score = torch.where(batch["qm_batch"][None, :] == ids[:, None], score[None, :], -1.)
    top = score.topk(min(k, score.size(1)), dim=1).values
    n = (top >= 0).sum(-1)
    return (top.clamp_min(0).sum(-1)/n.clamp_min(1)).sum()/(n > 0).sum().clamp_min(1)


class UncertaintyMTL(nn.Module):
    """Original uncertainty weighting, exp(-s)*L+s, per configured loss."""
    def __init__(self, keys: Sequence[str]):
        super().__init__()
        self.logvars = nn.ParameterDict({k: nn.Parameter(torch.zeros(())) for k in keys})

    def weight(self, key: str, loss: Tensor) -> Tensor:
        s = self.logvars[key]
        return torch.exp(-s)*loss + s

    def sigmas(self) -> dict:
        return {k: float(torch.exp(.5*v.detach()).cpu()) for k, v in self.logvars.items()}


class LossEngine:
    def __init__(self, cfg: dict, energy: dict, mtl: UncertaintyMTL | None, start_lr: float):
        self.cfg, self.scale, self.mtl, self.start_lr = cfg, float(energy["scale_eV"]), mtl, start_lr
        self.spatial = cfg["trainer"].get("mode","").endswith("v4")
        self.monitor = None
        self.track = False
        self.criteria = {k: make_loss(v) for k, v in cfg["losses"].items()}
        self.base_weights = {k: float(v["weight"]) for k, v in cfg["losses"].items()}

    def scheduled_weights(self, lr: float) -> dict:
        w = self.cfg["weight_schedule"]
        e, g = float(w["w_ene"]), float(w["w_grad_max"])
        # Clip ratio to prevent negative or excessively large weights under OneCycle.
        r = min(1., max(0., lr / max(self.start_lr, 1e-30)))
        return {k: self.base_weights[k] * (e if any(fnmatch(k, p) for p in w["energy_keys"]) else e+(g-e)*r if any(fnmatch(k,p) for p in w["grad_keys"]) else 1.) for k in self.criteria}

    def __call__(self, pred: dict, batch: dict, lr: float) -> tuple[Tensor, dict, dict]:
        weights = self.scheduled_weights(lr)
        first = pred.get("energy", pred.get("dE"))
        if first is None:
            raise KeyError("Model must return energy or dE")
        total = first.new_zeros((), dtype=torch.float32)
        stats = {}
        opts = self.cfg["trainer"]
        dist = None
        self.terms = {}
        for k, criterion in self.criteria.items():
            p, t = normalize_shapes(pred[prediction_key(pred,k)].float(), batch["targets"][k].float())
            region = region_key(k)
            # Network predicts normalized energy; its coordinate/charge derivatives
            # are normalized too. Targets from adapters remain in physical units.
            if region and ("grad" in k or k.endswith("_esp")):
                p = p*self.scale
            mask = choose_mask(k, batch, self.cfg["masks"], p)
            p = torch.where(mask, p, torch.zeros_like(p))
            t = torch.where(mask, t, torch.zeros_like(t))
            raw = criterion(p,t)
            residual = p-t
            if k in ENERGY_NAMES:
                residual = residual*self.scale  # physical RMSE even for scaled modes
            frame_equal = bool(self.cfg["trainer"].get(f"{region}_equal_frame_weight", False)) if region else False
            num, den = reduce_stats(raw, mask, batch=batch, region=region, frame_equal=frame_equal)
            sq, _ = reduce_stats(residual.detach().square(), mask, batch=batch, region=region, frame_equal=frame_equal)
            mean = num/den.clamp_min(1)
            fraction = float(self.cfg["trainer"].get("qm_tail_fraction",0.))
            if fraction and region == "qm" and "grad" in k:
                tail = atom_tail(raw, mask, batch, int(self.cfg["trainer"].get("qm_top_k",4)))
                mean = (1.-fraction)*mean + fraction*tail
                num = mean*den
            if self.spatial and "grad" in k:
                if region == "mm":
                    if dist is None and (opts["mm_distance_weighting"] or self.monitor is not None):
                        dist = spatial.distances(batch)
                    if opts["mm_distance_weighting"] or opts["mm_tail_fraction"]:
                        mean = spatial.mm_objective(raw,mask,batch,dist,opts)
                        num = mean*den
                    if self.monitor is not None:
                        near = dist <= opts["mm_radius"]
                        self.monitor.record(k+"/near",residual,mask,near)
                        self.monitor.record(k+"/far",residual,mask,~near)
                elif region == "qm" and self.monitor is not None:
                    for channel,z in enumerate(opts["species"]):
                        self.monitor.record(k+"/Z"+str(z),residual,mask,batch["atom_types"]==channel)
            term = self.mtl.weight(k, mean) if self.mtl is not None else mean
            # Empty MM batch has no observation, including no uncertainty penalty.
            piece = torch.where(den > 0, term*weights[k], torch.zeros_like(term))
            if self.track:
                self.terms[k] = piece
            total = total + piece
            stats[k] = torch.stack((num.detach(), sq.detach(), den.detach()))
        return total, stats, weights


class EpochMetrics:
    """Accumulate numerators/counts on device; one host transfer at epoch end."""
    def __init__(self, keys: Sequence[str], device: torch.device):
        self.keys = list(keys)
        self.stats = torch.zeros((len(keys),3), dtype=torch.float64, device=device)
        self.total = torch.zeros((), dtype=torch.float64, device=device)
        self.weight_sum = np.zeros(len(keys), dtype=np.float64)
        self.lr_sum = 0.
        self.steps = 0

    def add(self, loss: Tensor, stats: dict, weights: dict, lr: float):
        self.stats += torch.stack([stats[k] for k in self.keys]).to(torch.float64)
        self.total += loss.detach().to(torch.float64)
        self.weight_sum += [weights[k] for k in self.keys]
        self.lr_sum += lr
        self.steps += 1

    def finish(self, *, require_observations: bool = True) -> dict:
        if not self.steps:
            raise ValueError("Empty training/evaluation loader")
        arr = self.stats.cpu().numpy()
        loss, rmse, counts = {}, {}, {}
        for k, (num,sq,den) in zip(self.keys,arr):
            if den == 0 and require_observations:
                raise ValueError(f"No valid observations for {k!r} in split; remove loss or adjust split")
            loss[k] = float(num/den) if den else float("nan")
            rmse[k] = math.sqrt(float(sq/den)) if den else float("nan")
            counts[k] = int(den)
        observed = [v for v in loss.values() if math.isfinite(v)]
        return {"total_loss": float(self.total.cpu())/self.steps,
                "total_loss_unw": float(np.mean(observed)) if observed else float("nan"),
                "loss": loss, "rmse": rmse, "counts": counts,
                "weight": dict(zip(self.keys, (self.weight_sum/self.steps).tolist())),
                "lr": self.lr_sum/self.steps, "steps": self.steps}
