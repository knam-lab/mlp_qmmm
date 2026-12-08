"""Versioned training-to-evaluation artifact contract. No training dependency."""
from pathlib import Path
from .artifacts import write_json
from .archive import read_json

MANIFEST = "run_manifest.json"
VERSION = 1


def artifact_reference(root: Path, path: Path) -> str:
    root, path = root.resolve(), path.resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def write_run_manifest(root: Path, *, status: str, artifacts: dict, layout: str, best_epoch=None):
    write_json(root / MANIFEST, {
        "format": "mlp-qmmm-training-run", "version": VERSION,
        "status": status, "layout": layout, "best_epoch": best_epoch,
        "artifacts": {k: artifact_reference(root, v) if v is not None else None for k, v in artifacts.items()},
    })


def load_manifest(root: Path) -> dict:
    path = root / MANIFEST
    if not path.is_file():
        return {}  # Pre-manifest legacy run.
    m = read_json(path)
    if m.get("format") != "mlp-qmmm-training-run" or m.get("version") != VERSION:
        raise ValueError(f"Unsupported run manifest format/version: {path}")
    if m.get("status") != "complete":
        raise ValueError(f"Training run is not complete: {path}")
    if m.get("layout") not in ("dense", "packed") or not isinstance(m.get("artifacts"), dict):
        raise ValueError(f"Invalid run manifest: {path}")
    return m


def artifact_path(root: Path, manifest: dict, name: str, legacy=None):
    """A declared null is unavailable, not a reason to read stale legacy files."""
    value = manifest["artifacts"].get(name) if manifest else legacy
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path
