from pathlib import Path
import os, json, hashlib, tempfile, warnings
import torch


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def save(path, data):
    atomic(
        path, lambda f: f.write(json.dumps(data, indent=2, allow_nan=False).encode())
    )


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def commit(root, state, improved):
    d = root / "checkpoints"
    p = d / f"epoch-{state['epoch']:08d}.pt"
    atomic(p, lambda f: torch.save(state, f))
    info = dict(
        file=p.name,
        epoch=state["epoch"],
        step=state["step"],
        sha256=digest(p),
        improved=improved,
    )
    save(p.with_suffix(".json"), info)
    save(d / "latest.json", info)
    if improved:
        save(d / "best.json", info)
    keep = {read(d / "best.json")["file"]} if (d / "best.json").exists() else set()
    for old in sorted(d.glob("epoch-*.json"))[:-3]:
        if old.with_suffix(".pt").name not in keep:
            old.with_suffix(".pt").unlink(missing_ok=True)
            old.unlink(missing_ok=True)


def select(root, which="auto"):
    root = Path(root)
    meta = read(root / "run.json")
    if meta["trainer"] == "trainer-legacy":
        if which not in ("auto", "best"):
            raise ValueError("Legacy replay saves BEST only")
        p = root / "best.pt"
        return p, torch.load(p, map_location="cpu", weights_only=True)
    d = root / "checkpoints"
    entries = []
    for j in d.glob("epoch-*.json"):
        try:
            info = read(j)
            if info["file"] != j.with_suffix(".pt").name:
                raise ValueError("invalid checkpoint name")
            entries.append(info)
        except Exception as exc:
            warnings.warn(str(exc))
    entries.sort(key=lambda x: x["step"], reverse=True)
    if (
        which == "auto"
        and meta["status"] == "completed"
        and not any(x["improved"] for x in entries)
    ):
        warnings.warn("No BEST checkpoint. Falling back to latest committed epoch.")
    if which == "best" or (which == "auto" and meta["status"] == "completed"):
        best = [x for x in entries if x["improved"]]
        entries = (
            best
            if which == "best"
            else best + [x for x in entries if not x["improved"]]
        )
    elif which not in ("latest", "auto"):
        entries = [
            x
            for x in entries
            if str(x["step"]) == str(which)
            or x["file"] == str(which)
            or str((d / x["file"]).resolve()) == str(Path(which).resolve())
        ]
    for x in entries:
        p = d / x["file"]
        try:
            if digest(p) != x["sha256"]:
                raise ValueError("Checksum mismatch")
            s = torch.load(p, map_location="cpu", weights_only=True)
            if s["fingerprint"] != meta["fingerprint"] or s["step"] != x["step"]:
                raise ValueError("Checkpoint metadata mismatch")
            return p, s
        except Exception as exc:
            if which not in ("auto", "latest"):
                raise
            warnings.warn(f"Skipping {p}: {exc}")
    raise FileNotFoundError("No valid checkpoint for " + str(which))
