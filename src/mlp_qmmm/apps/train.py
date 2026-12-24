import argparse, json, os, time, shutil, sys
from types import SimpleNamespace
from pathlib import Path
import yaml, torch
from ..config.options import resolve, preset
from ..contracts.plugins import trainers
from ..contracts.models import IDS
from ..artifacts.io import save, read
from ..data.multisystem import prepare
from ..data.table import Table
from ..losses.objective import check
from ..initialization.fresh import seed


def resources(c):
    t = c["trainer"]
    device = t["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    cores = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    cores = min(
        cores, int(os.getenv("SLURM_CPUS_PER_TASK", os.getenv("NSLOTS", cores)))
    )
    t["threads"] = min(cores, t["threads"])
    c["processing"]["workers"] = min(cores, c["processing"]["workers"])
    return dict(
        device=device,
        cpus=cores,
        threads=t["threads"],
        workers=c["processing"]["workers"],
        storage=c["processing"]["storage"],
        free_disk=shutil.disk_usage(".").free,
        free_vram=torch.cuda.mem_get_info(device)[0]
        if device.startswith("cuda")
        else None,
    )


def launch(raw, limit=None, dry=False):
    c = resolve(raw)
    t = c["trainer"]
    p = c["processing"]
    root = Path(t["output"]).resolve()
    info = resources(c)
    print(json.dumps(info))
    if dry:
        return
    seed(p["seed"])
    torch.set_num_threads(t["threads"])
    restart = c["initialization"]["mode"] == "resume"
    if limit and t["name"] == "trainer-legacy":
        raise ValueError("Legacy trainer cannot pause")
    if restart:
        prior = read(root / "run.json")
        table = Table(prior["dataset"], p["storage"], cache_mb=p["cache_mb"])
        if prior["status"] == "completed":
            raise ValueError(
                "Completed run. Use pretrained initialization in a new directory."
            )
        if prior["fingerprint"] != table.fingerprint:
            raise ValueError("Data changed")
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Select a new output directory or resume")
        root.mkdir(parents=True, exist_ok=True)
        table = prepare(c, root / "dataset")
    report = read(table.root / "data_map.json")
    print(
        "Data map:",
        json.dumps({k: v["valid"] for k, v in report["__all__"]["after"].items()}),
        report["__all__"]["splits"],
    )
    save(root / "data_map.json", report)
    if p["stop_after"] == "cleanup":
        print("Saved", table.root)
        return
    shift = check(c, table)
    spec = trainers()[t["name"]]
    if restart:
        original = read(root / "resolved.json")
        for k in c:
            if k != "initialization" and c[k] != original[k]:
                raise ValueError("Resume mismatch in " + k)
        c["initialization"] = dict(original["initialization"], mode="resume")
        if prior["resources"]["device"] != info["device"]:
            raise ValueError("Resume requires same device")
    else:
        save(root / "resolved.json", c)
    ctx = SimpleNamespace(
        table=table,
        root=root,
        config=c,
        device=info["device"],
        shift=shift,
        limit=limit,
    )
    meta = dict(
        version="0.9.0",
        trainer=t["name"],
        trainer_version=spec.version,
        status="running",
        dataset=str(table.root),
        fingerprint=table.fingerprint,
        shift=shift,
        resources=info,
        recovery=spec.recovery,
        started=time.time(),
        python=sys.version,
        torch=str(torch.__version__),
    )
    save(
        root / "capabilities.json",
        dict(
            trainer=spec.name,
            layouts=spec.layouts,
            exact_epoch_resume=spec.recovery,
            distributed="unavailable",
            amp="unavailable",
            cuda="unverified",
            checkpoint="best and recent" if spec.recovery else "best only",
            **spec.capabilities,
        ),
    )
    save(root / "run.json", meta)
    try:
        epoch = spec.load()(ctx)
        meta["status"] = (
            "interrupted"
            if limit and epoch >= limit and epoch < t["epochs"]
            else "completed"
        )
    except BaseException as exc:
        meta.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=str(exc),
        )
        raise
    finally:
        meta["elapsed"] = time.time() - meta["started"]
        save(root / "run.json", meta)
    return root


def main():
    a = argparse.ArgumentParser(
        description="Train a potential or prepare a reusable dataset"
    )
    a.add_argument("config", nargs="?")
    a.add_argument("--template", choices=IDS)
    a.add_argument("--level", type=int, default=3)
    a.add_argument("--legacy", action="store_true")
    a.add_argument("--resume", type=Path)
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--pause-after", type=int)
    args = a.parse_args()
    if args.template:
        if args.legacy and args.template != "dpmm-static":
            a.error("Legacy replay requires dpmm-static")
        print(
            yaml.safe_dump(
                preset(args.template, args.level, args.legacy), sort_keys=False
            )
        )
        return
    if args.resume:
        raw = read(args.resume / "resolved.json")
        if Path(raw["trainer"]["output"]).resolve() != args.resume.resolve():
            a.error(
                "Resume from the original working directory or use an absolute trainer.output"
            )
        raw["initialization"]["mode"] = "resume"
    elif args.config:
        raw = yaml.safe_load(Path(args.config).read_text())
    else:
        a.error("Supply a configuration, --template or --resume")
    if args.pause_after and raw.get("trainer", {}).get("name") == "trainer-legacy":
        a.error("Pause unavailable in legacy")
    launch(raw, args.pause_after, args.dry_run)


if __name__ == "__main__":
    main()
