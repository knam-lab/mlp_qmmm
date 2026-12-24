import argparse, json, time
from pathlib import Path
import torch, yaml
from ..artifacts.io import read, save, select
from ..contracts.models import build
from ..data.table import Table
from ..testing.report import evaluate
from ..testing.export import export


def analyze(
    run,
    checkpoint="auto",
    split="test",
    level=3,
    device="cpu",
    dataset=None,
    output=None,
    export_md=False,
    system=None,
):
    root = Path(run).resolve()
    dest = Path(
        output or root.parent / (root.name + "-report-" + str(time.time_ns()))
    ).resolve()
    if dest == root or root in dest.parents or (dest / "report.json").exists():
        raise ValueError("Choose a fresh report location outside the source run")
    if not (root / "resolved.json").exists():
        if export_md or dataset:
            raise ValueError(
                "0.8 replay requires the original data and supports evaluation only"
            )
        from ..compat.reader import analyze08

        return analyze08(root, checkpoint, device, split, dest, level)
    meta = read(root / "run.json")
    c = read(root / "resolved.json")
    if meta["trainer"] == "trainer-legacy" and not c.get("legacy_options", {}).get(
        "mm_equal_frame_weight", True
    ):
        import warnings

        warnings.warn(
            "Reports are frame-weighted. Legacy per-component training reductions can differ."
        )
    torch.set_num_threads(c["trainer"]["threads"])
    result = dict(
        run=str(root),
        status=meta["status"],
        architecture=c["model"]["architecture"],
        training_level=c["model"]["level"],
        split=split,
    )
    history = root / "metrics.jsonl"
    if history.exists():
        result["history"] = []
        for line in history.read_text().splitlines():
            try:
                result["history"].append(json.loads(line))
            except ValueError:
                continue
    elif (root / "logs/train_val_metrics.csv").exists():
        result["legacy_history"] = (root / "logs/train_val_metrics.csv").read_text()
    try:
        path, s = select(root, checkpoint)
        result.update(checkpoint=str(path), epoch=s["epoch"], step=s.get("step"))
        table = Table(dataset or meta["dataset"], "disk")
    except FileNotFoundError as exc:
        if checkpoint != "auto" or export_md:
            raise
        result["metadata_only"] = str(exc)
    else:
        if table.fingerprint != meta["fingerprint"]:
            raise ValueError("Dataset mismatch")
        net = build(c["model"])
        net.load_state_dict(s["model_state"])
        net.to(device).eval()
        if not 1 <= level <= 5:
            raise ValueError("Evaluation level 1–5")
        size = [1, 4, 16, 32, 64][level - 1]
        if not table.indices(split):
            result["metadata_only"] = (
                "No frames in selected split. Choose another split to evaluate."
            )
        else:
            result.update(evaluate(net, table, c, device, meta["shift"], split, size))
        if export_md:
            export(net, table, c, meta["shift"], system, dest / "md")
    save(dest / "report.json", result)
    print(
        dest,
        result.get("checkpoint"),
        result.get("rmse", {}).get("overall", result.get("metadata_only")),
    )
    return result


def main():
    a = argparse.ArgumentParser(description="Read-only analysis of a v0.9 run")
    a.add_argument("run", nargs="?")
    a.add_argument("--config")
    for k in ("checkpoint", "split", "device", "dataset", "output", "system"):
        a.add_argument("--" + k)
    a.add_argument("--level", type=int)
    a.add_argument("--export-md", action="store_true", default=None)
    kw = vars(a.parse_args())
    cfg = kw.pop("config")
    options = yaml.safe_load(Path(cfg).read_text()) if cfg else {}
    options.update({k: v for k, v in kw.items() if v is not None})
    if "run" not in options:
        a.error("Supply a run directory")
    analyze(**options)


if __name__ == "__main__":
    main()
