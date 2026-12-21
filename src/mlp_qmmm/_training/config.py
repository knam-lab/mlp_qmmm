"""Training: config implementation."""
from __future__ import annotations

from mlp_qmmm.a_input_types.utils import _energy_transform_parameters
from mlp_qmmm.a_input_types.utils import add_training_targets
from mlp_qmmm.a_input_types.utils import compute_energy_stats
from mlp_qmmm.a_input_types.utils import resolve_energy_mode
from mlp_qmmm.core.contracts import FLEX_INPUTS, MODELS, STATIC_INPUTS, target_key
from mlp_qmmm.core.metrics import make_loss
from typing import Mapping
import copy
import math
import numpy as np
import random
import torch


from .lr_restart import DEFAULTS as RESTART_DEFAULTS, resolve_restart_options


def config_defaults(flex: bool) -> dict:
    return {
        "trainer": {
            "seed": 42, "epochs": 500, "batch_size": 16, "num_workers": 0,
            "pin_memory": True, "persistent_workers": False,
            "val_fraction": .2, "test_fraction": .1,
            "mm_equal_frame_weight": True, "qm_equal_frame_weight": False,
            "energy_stats_scope": "train", "rot_aug": True, "center": True,
            "val_rot_eval": False, "test_rot_eval": False, "grad_clip": 5.,
            "amp": "off", "early_stop_patience": 20, "early_stop_min_delta": 1e-4,
            "monitor": "val_unw", "print_units": "eV", "print_detail": "short",
            "print_every": 1, "progress_every": 20, "live_progress": True,
            "save_progress": True, "save_script_every": 0, "export_script": not flex,
            "save_last": True, "overwrite": False, "save_test_data": True,
            "resume_from": None, "pretrained_from": None,
            "max_qm_atoms_per_batch": None, "max_qq_pairs_per_batch": None,
            "max_qmmm_pairs_per_batch": None,
            "goal_stop": {"enabled": False, "check_every": 1, "patience": 1,
                          "units": "kcal", "thresholds": {}},
        },
        "optim": {"lr": 5e-4, "weight_decay": 0., "schedule": "plateau",
                  "plateau": {"factor": .5, "patience": 10, "min_lr": 1e-6, "threshold": 1e-4},
                  "exponential": {"factor": .99, "min_lr": 1e-6},
                  "exponential_restart": dict(RESTART_DEFAULTS),
                  "mixed": {"exp_factor": .99, "min_lr": 1e-6, "patience": 8,
                            "threshold": 1e-4, "plat_factor": .5, "cooldown": 0}},
        "weighting": {"uncertainty": True},
        "weight_schedule": {"energy_keys": ["dE", "energy"], "grad_keys": ["qm_*", "mm_*"],
                            "w_ene": 1., "w_grad_max": 100.},
        "adapter_kwargs": {}, "masks": {},
    }


def _merge(base: dict, override: Mapping) -> dict:
    result = copy.deepcopy(base)
    for k, v in override.items():
        result[k] = _merge(result[k], v) if isinstance(v, Mapping) and isinstance(result.get(k), dict) else copy.deepcopy(v)
    return result


def resolve_config(user_cfg: dict, flex: bool) -> dict:
    if not isinstance(user_cfg, dict):
        raise ValueError("YAML root must be a mapping")
    cfg = _merge(config_defaults(flex), user_cfg)
    if not cfg.get("input") and cfg.get("datasets"):
        cfg["input"] = [p for d in cfg["datasets"] if isinstance(d,dict) and "input" in d for p in (d["input"] if isinstance(d["input"],list) else [d["input"]])]
    for k in ("adapter", "input", "model", "losses"):
        if not cfg.get(k):
            raise ValueError(f"Required configuration section: {k}")
    for k in ("model", "trainer", "losses", "optim", "adapter_kwargs", "weighting", "weight_schedule", "masks"):
        if not isinstance(cfg[k], dict):
            raise ValueError(f"{k} must be a mapping")
    t, m, a, o = (cfg[k] for k in ("trainer", "model", "adapter_kwargs", "optim"))
    from mlp_qmmm.core.contracts import migrate_model
    migrate_model(m)
    if t.get("cleanup_only"):
        if t.get("resume_from") or t.get("pretrained_from") or t.get("overwrite"):
            raise ValueError("Cleanup requires a fresh output directory")
        a.pop("exit_after_parse",None)
        a.pop("save_numpy",None)
        t["device"]="cpu"
        t["amp"]="off"
    if t.get("source_format","checkpoint") not in ("checkpoint","script"):
        raise ValueError("Unknown source format")
    if t.get("finetuner","full") not in ("full","head","lora","qlora"):
        raise ValueError("Invalid finetuner")
    if (t.get("finetuner","full")!="full" or t.get("preserve_split")) and not (t["resume_from"] or t["pretrained_from"]):
        raise ValueError("Select a pretrained source for transfer")
    if type(t.get("rank",8)) is not int or t.get("rank",8)<1 or not 0<float(t.get("alpha",16))<math.inf:
        raise ValueError("Require positive rank and alpha")
    if o.get("algorithm","adam") not in ("adam","adamw"):
        raise ValueError("Choose adam or adamw")
    if o.get("schedule")=="warmup_cosine" and not (0<int(o.get("warmup_epochs",5))<int(t["epochs"]) and 0<=o.get("min_lr",1e-6)<o["lr"]):
        raise ValueError("Check warmup_epochs, epochs and min_lr")
    from .spatial import validate
    validate(t,flex,cfg["weighting"].get("uncertainty",False))
    for key in ("resume_from", "pretrained_from"):
        if t[key] is not None and (not isinstance(t[key], str) or not t[key].strip()):
            raise ValueError(f"trainer.{key} must be a nonempty path or null")
    if t["resume_from"] and t["pretrained_from"]:
        raise ValueError("Choose resume_from or pretrained_from, not both")
    if (t["resume_from"] or t["pretrained_from"]) and t["overwrite"]:
        raise ValueError("Restart requires a new output directory and overwrite=false")
    for key in ("amp", "print_detail", "energy_stats_scope"):
        t[key] = str(t[key]).lower()
    o["schedule"] = str(o["schedule"]).lower()
    if m.get("architecture"):
        name = str(m["architecture"]).lower()
        if name not in MODELS:
            raise ValueError(f"Unknown architecture {name!r}; choose {list(MODELS)}")
        m["architecture"] = name
        if name.startswith(("egnn_v04","eie-egnn-v04")):
            md = m.setdefault("md_stability", {})
            for key in ("enabled","repulsion","quintic_cutoff","pair_readout"):
                md.setdefault(key, True)
            m.setdefault("descriptor", {}).setdefault("smooth_message_cutoff", True)
            if not md["enabled"] or not md["quintic_cutoff"]:
                raise ValueError("v0.4 requires MD conditioning and quintic cutoffs")
        module, cls, packed = MODELS[name]
        if packed != flex:
            raise ValueError(f"{name} requires the {'flexible' if packed else 'static'} trainer")
        for k, v in (("module", "mlp_qmmm.b_nn_types." + module), ("class", cls)):
            if k in m and m[k] != v:
                raise ValueError(f"model.{k} conflicts with architecture={name}")
            m[k] = v
    if not m.get("module") or not m.get("class"):
        raise ValueError("Set model.architecture or model.module and model.class")
    for module, cls, packed in MODELS.values():
        if m["class"] == cls and packed != flex:
            raise ValueError(f"{cls} requires the {'flexible' if packed else 'static'} trainer")
    m.setdefault("inputs", list(FLEX_INPUTS if flex else STATIC_INPUTS))
    if not isinstance(m["inputs"], list) or not m["inputs"] or len(set(m["inputs"])) != len(m["inputs"]):
        raise ValueError("model.inputs must be a nonempty list of unique input names")
    if m["class"] in {v[1] for v in MODELS.values()} and m["inputs"] != list(FLEX_INPUTS if flex else STATIC_INPUTS):
        raise ValueError("model.inputs must follow the built-in architecture forward signature")
    if t.get("dataparallel"):
        raise ValueError("DataParallel is not supported: original trainer bypassed it; packed graph IDs cannot be scattered naively. Use one GPU per process.")
    for k in ("epochs", "batch_size", "print_every", "progress_every"):
        if int(t[k]) < 1:
            raise ValueError(f"trainer.{k} must be >= 1")
    for k in ("num_workers", "early_stop_patience", "save_script_every"):
        if int(t[k]) < 0:
            raise ValueError(f"trainer.{k} must be >= 0")
    val, test = float(t["val_fraction"]), float(t["test_fraction"])
    if not (0 < val < 1 and 0 <= test < 1 and val + test < 1):
        raise ValueError("Require val_fraction > 0, test_fraction >= 0, sum < 1")
    if t["energy_stats_scope"] not in ("train", "all"):
        raise ValueError("energy_stats_scope must be train or all")
    if t["amp"] not in ("off", "fp16", "bf16"):
        raise ValueError("amp must be off, fp16 or bf16")
    if o["schedule"] not in ("plateau", "exponential", "mixed", "onecycle", "none", "warmup_cosine", "exponential_restart"):
        raise ValueError("Unknown optim.schedule")
    if not math.isfinite(float(o["lr"])) or float(o["lr"]) <= 0:
        raise ValueError("optim.lr must be finite and positive")
    if o["schedule"] == "exponential_restart":
        o["exponential_restart"] = resolve_restart_options(o["exponential_restart"], float(o["lr"]))
    if float(t["grad_clip"]) < 0 or float(t["early_stop_min_delta"]) < 0:
        raise ValueError("grad_clip and early_stop_min_delta must be nonnegative")
    if t["print_detail"] not in ("short", "full"):
        raise ValueError("print_detail must be short or full")
    if str(t["print_units"]).lower() not in ("ev", "kcal", "kcal/mol", "kcalmol"):
        raise ValueError("print_units must be eV or kcal/mol")
    if str(cfg["adapter"]).lower() in ("numpy", "numpy_folder"):
        if t.get("mode","").endswith("v4"):
            a.setdefault("max_mm", None)
        if flex:
            a.setdefault("flex", True)
            a.setdefault("max_qm", None)
            a.setdefault("max_mm", None)
            if not a["flex"]:
                raise ValueError("Flexible NumPy training requires adapter_kwargs.flex=true")
        else:
            if a.get("flex", False):
                raise ValueError("Static NumPy training requires adapter_kwargs.flex=false")
        if "energy_mode" not in a:
            raise ValueError("NumPy adapter requires adapter_kwargs.energy_mode")
    a["energy_mode"] = resolve_energy_mode(a.get("energy_mode"), bool(a.get("demean", True)))
    if int(t.get("qm_top_k",4)) < 1 or not 0 <= float(t.get("qm_tail_fraction",0)) <= 1:
        raise ValueError("Require qm_top_k >= 1 and qm_tail_fraction in [0,1]")
    scan_weights = [float(t.get(k,0)) for k in ("curvature_weight","repulsion_weight")]
    if any(not math.isfinite(v) or v < 0 for v in scan_weights):
        raise ValueError("Invalid scan weights")
    if any(scan_weights):
        if (m.get("architecture") != "eie-egnn-v04" or not t.get("scan_file")
                or not a["energy_mode"].startswith("high") or not m["md_stability"]["repulsion"]):
            raise ValueError("Reference scans require scan_file, static egnn_v04 and direct high energy with physical core")
    stability = m.get("md_stability") or {}
    from mlp_qmmm.b_nn_types.md_physics import validate_contacts
    validate_contacts(stability)
    if stability.get("stretch_pairs"):
        from mlp_qmmm.b_nn_types.md_physics import StretchPrior
        if not (stability.get("enabled") and stability.get("repulsion", True)
                and m["class"] == "EIEGNNEquivariant"):
            raise ValueError("Stretch pairs require static MD E-GNN with full nuclear repulsion")
        StretchPrior(stability["stretch_pairs"])
    if stability.get("enabled", False):
        if m["class"] not in ("EIEGNNEquivariant", "EIEGNNEquivariantFlex"):
            raise ValueError("md_stability is supported only for E-GNN architectures")
        from mlp_qmmm.b_nn_types.md_physics import options
        md = options(cfg)
        if md.get("repulsion", True) and a["energy_mode"].startswith("diff"):
            raise ValueError("Full nuclear repulsion is not appropriate for delta learning; set md_stability.repulsion=false")
        if md.get("repulsion", True) and (cfg.get("energy_normalization", {}).get("scale", "none") != "none" or cfg.get("energy_normalization", {}).get("method") == "atomic_reference_zscore" or a["energy_mode"].endswith(("zscore", "divmean"))):
            raise ValueError("Use unscaled (possibly demeaned) energy with the physical nuclear prior")
        if t["amp"] != "off":
            raise ValueError("MD stability preset requires AMP off; validate force second derivatives in FP32")
        for key in ("energy", "qm_grad", "mm_grad"):
            # General names or appropriate high/low/delta aliases are accepted.
            matches = [k for k,v in cfg["losses"].items() if isinstance(v,dict) and float(v.get("weight",1))>0 and (k==key or (key=="energy" and k=="dE") or (key=="qm_grad" and k in ("qm_grad_high","qm_grad_low","qm_dgrad")) or (key=="mm_grad" and k in ("mm_grad_high","mm_grad_low","mm_dgrad","mm_espgrad","mm_esp_grad","mm_espgrad_high","mm_espgrad_low","mm_espgrad_d")))]
            if not matches:
                raise ValueError(f"MD stability requires positive supervision for {key}")
    for name, spec in cfg["losses"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"losses.{name} must be a mapping")
        spec.setdefault("type", "mse")
        spec.setdefault("weight", 1.)
        make_loss(spec)
        if not math.isfinite(float(spec["weight"])) or float(spec["weight"]) < 0:
            raise ValueError(f"losses.{name}.weight must be nonnegative")
        target_key(name, a["energy_mode"])
    if not any(float(spec["weight"]) > 0 for spec in cfg["losses"].values()):
        raise ValueError("At least one loss must have positive weight")
    for key in ("max_qm_atoms_per_batch", "max_qq_pairs_per_batch", "max_qmmm_pairs_per_batch"):
        if t[key] is not None and (not flex or int(t[key]) < 1 or int(t[key]) != t[key]):
            raise ValueError(f"trainer.{key} requires flexible training and a positive integer or null")
    mon = t["monitor"]
    if mon != "val_unw" and not (isinstance(mon, str) and mon.startswith("rmse:") and mon[5:] in cfg["losses"]):
        raise ValueError("monitor must be val_unw or rmse:<configured loss key>")
    g = t["goal_stop"]
    if g["enabled"]:
        if int(g["check_every"]) < 1 or int(g["patience"]) < 1 or not g["thresholds"]:
            raise ValueError("Enabled goal_stop requires positive check_every/patience and thresholds")
        if str(g["units"]).lower() not in ("ev", "kcal", "kcal/mol", "kcalmol"):
            raise ValueError("goal_stop.units must be eV or kcal/mol")
        for k, v in g["thresholds"].items():
            if k not in cfg["losses"] or not math.isfinite(float(v)) or float(v) < 0:
                raise ValueError(f"Invalid goal_stop threshold for {k}")
    if not math.isfinite(float(cfg["weight_schedule"]["w_ene"])) or not math.isfinite(float(cfg["weight_schedule"]["w_grad_max"])) or min(float(cfg["weight_schedule"][k]) for k in ("w_ene", "w_grad_max")) <= 0:
        raise ValueError("Weight schedule factors must be positive and finite")
    from mlp_qmmm.core.multisystem import validate_options
    validate_options(cfg, flex)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_indices(n: int, val_fraction: float, test_fraction: float, seed: int) -> dict[str, list[int]]:
    n_val = max(1, round(n * val_fraction))
    n_test = max(1, round(n * test_fraction)) if test_fraction else 0
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Not enough frames ({n}) for nonempty requested splits")
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return {"train": indices[:n_train], "val": indices[n_train:n_train+n_val], "test": indices[n_train+n_val:]}


def prepare_energy(frames: list[dict], split: dict, cfg: dict) -> dict:
    mode = cfg["adapter_kwargs"]["energy_mode"]
    scope = cfg["trainer"]["energy_stats_scope"]
    reference_frames = [frames[i] for i in split["train"]] if scope == "train" else frames
    stats = compute_energy_stats(reference_frames)
    add_training_targets(frames, energy_mode=mode, stats=stats,
                         compute_deltas=bool(cfg["adapter_kwargs"].get("compute_deltas", True)))
    reference, scale = _energy_transform_parameters(mode, stats)
    return {"mode": mode, "scope": scope, "reference_eV": reference, "scale_eV": scale,
            "stats": stats, "model_energy": "(raw_energy_eV-reference_eV)/scale_eV",
            "model_derivatives": "normalized; multiply by scale_eV for physical derivatives"}
