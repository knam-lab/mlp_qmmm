"""Agent-facing calls. All paths resolve relative to the current working directory."""

import json
from pathlib import Path

import yaml

from .acquisition import acquire
from .core.contracts import MODELS, migrate_model
from .core.schema import validate_config
from .diagnostics import diagnose
from .ensemble import calibrate
from .ensemble import fit as ensemble
from .ensemble import score as analyze
from .profiling import UNITS, profile
from .validation import Predictor, validate


def recommend(c):
    from ._training.config import resolve_config

    p = profile(c)
    arch = c.get(
        "architecture", "eie-egnn-v04" + ("-flex" if p["requires_flex"] else "")
    )
    if arch not in MODELS or (p["requires_flex"] and not MODELS[arch][2]):
        raise ValueError("Choose compatible registered architecture")
    level = c["level"]
    if level not in ("high", "low") or not all("E_" + level in r for r in p["rows"]):
        raise ValueError(
            "Need consistent low or high energy labels. Use analyze for unlabeled data."
        )
    cfg = yaml.safe_load(
        (Path(__file__).parent / "presets" / f"trainer_{arch}.yaml").read_text()
    )
    cfg["input"] = c["input"]
    cfg["adapter_kwargs"].update(
        {**UNITS, **c.get("units", {})}, energy_mode=level + "_demean"
    )
    for k in ("qm_grad", "mm_grad"):
        if not all("max_" + k + "_" + level in r for r in p["rows"]):
            cfg["losses"].pop(k, None)
    cfg["trainer"].update(
        out_dir=c["out_dir"], device=c.get("device", "cpu"), gradient_norm_interval=50
    )
    groups = {r.get("trajectory_id", "") for r in p["rows"]}
    if "" not in groups and len(groups) >= 3:
        cfg["split"] = {"strategy": "grouped_trajectory"}
    if p["flagged"] or p["duplicates"]:
        raise ValueError(
            "Review flagged frames or repeated geometries before automatic recommendation"
        )
    validate_config("trainer", cfg)
    resolve_config(cfg, MODELS[arch][2])
    return cfg


def train(c):
    from . import b_training, b_training_flex

    validate_config("trainer", c)
    m = c["model"].copy()
    migrate_model(m)
    flex = MODELS[m["architecture"]][2]
    t = c["trainer"]
    if c.get("adapter") not in ("numpy", "numpy_folder"):
        raise ValueError("Use the legacy CLI for non-NPZ adapters")
    if t.get("overwrite"):
        raise ValueError("Agent training requires overwrite=false")
    root = Path(t["out_dir"])
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use an empty agent training directory")
    (b_training_flex if flex else b_training).run(c)
    return dict(
        out_dir=str(root), status="cleaned" if t.get("cleanup_only") else "completed"
    )


def finetune(c):
    if not c["trainer"].get("pretrained_from"):
        raise ValueError("Specify trainer.pretrained_from")
    return train(c)


def predict(c):
    """Physical output for a single frame, with full Cartesian derivatives."""
    from .profiling import files, read_frame

    paths = files(c)
    if len(paths) != 1:
        raise ValueError("predict expects one frame")
    f, meta = read_frame(paths[0], c.get("units", {}))
    model = Predictor(c["run_dir"], c.get("device", "cpu"))
    e, q, m = model(f)
    return dict(
        **meta,
        energy_eV=e,
        qm_grad_eV_A=q.tolist(),
        mm_grad_eV_A=m.tolist(),
        level=model.level,
    )


def inspect(c):
    root = Path(c["run_dir"])
    return {
        name: json.loads((root / (name + ".json")).read_text())
        for name in ["model_io", "lineage", "training_summary"]
        if (root / (name + ".json")).exists()
    } or _missing()


def _missing():
    raise ValueError("No run metadata found")


def compare(c):
    return analyze(c, compare=True)


def review(c):
    """Conservative numerical triage. Cannot release a production model."""
    check = validate(c)
    evaluation = compare({**c, "runs": [c["run_dir"]]})
    metrics = next(iter(evaluation["metrics"].values()))
    rows = check["rows"]
    metrics["fd_error"] = max(
        min(p["error"] for p in r["probes"] if p["region"] == region)
        for r in rows
        for region in {p["region"] for p in r["probes"]}
    )
    metrics["symmetry_error"] = max(
        s["max_dgrad"] for r in rows for s in r["symmetry"].values()
    )
    limits = c["limits"]
    required = {
        "fd_error",
        "symmetry_error",
        "energy_rmse",
        "qm_component_rmse",
        "qm_max",
    }
    if c.get("script_parity"):
        required.update(["script_energy_error", "script_gradient_error"])
        metrics["script_energy_error"] = max(r["script_error"][0] for r in rows)
        metrics["script_gradient_error"] = max(max(r["script_error"][1:]) for r in rows)
    import math

    if not required <= limits.keys() or not all(
        k in required and math.isfinite(v) and v >= 0 for k, v in limits.items()
    ):
        raise ValueError("Provide all nonnegative limits for " + str(sorted(required)))
    failures = [k for k in sorted(required) if metrics[k] > limits[k]]
    if any(r["flags"] for r in evaluation["rows"]):
        failures.append("geometry")
    if {
        "symmetry_error",
        "fd_error",
        "script_gradient_error",
        "script_energy_error",
    } & set(failures):
        action = "investigate_derivatives"
    elif failures:
        action = "review_coverage_and_labels"
    else:
        action = "eligible_for_external_md_screen"
    return dict(
        metrics=metrics,
        limits=limits,
        failures=failures,
        next_action=action,
        production_approved=False,
    )


COMMANDS = {
    f.__name__: f
    for f in [
        predict,
        diagnose,
        profile,
        recommend,
        train,
        finetune,
        validate,
        inspect,
        compare,
        review,
        acquire,
        calibrate,
    ]
}
COMMANDS.update(ensemble=ensemble, analyze=analyze)


def cli():
    import argparse
    import contextlib
    import sys

    parser = argparse.ArgumentParser(description="MLP-QMMM numerical workflow tools")
    parser.add_argument("action", choices=sorted(COMMANDS))
    parser.add_argument("config", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        if args.output and args.output.exists():
            raise FileExistsError(args.output)
        c = yaml.safe_load(args.config.read_text())
        with contextlib.redirect_stdout(sys.stderr):
            result = COMMANDS[args.action](c)
        payload = json.dumps(result, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x") as out:
                out.write(
                    yaml.safe_dump(result, sort_keys=False)
                    if args.action == "recommend"
                    else payload + "\n"
                )
            print(json.dumps(dict(output=str(args.output), action=args.action)))
        else:
            print(payload)
    except Exception as e:
        print(json.dumps(dict(error=type(e).__name__, message=str(e))), file=sys.stderr)
        raise SystemExit(1)
