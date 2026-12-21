"""Unified training/configuration command. Existing module entry points remain."""
from __future__ import annotations
import argparse
import json
from .core.schema import schema, validate_config
from pathlib import Path
import yaml


def main(trainer_mode=None):
    import sys
    if trainer_mode is None and len(sys.argv)>1 and not sys.argv[1].startswith("-"):
        from .api import COMMANDS,cli
        if sys.argv[1] in COMMANDS or sys.argv[1]=="actions":
            if sys.argv[1]=="actions":
                print(json.dumps(sorted(COMMANDS)))
                return
            return cli()
    parser = argparse.ArgumentParser(description="MLP-QMMM training and configuration")
    parser.add_argument("config", type=Path, nargs="?", help="YAML training configuration")
    parser.add_argument("--layout", choices=["static", "flex"], help="Required only for custom architecture without known layout")
    parser.add_argument("--check-config", action="store_true", help="Validate and print resolved configuration; do not load data")
    parser.add_argument("--schema", action="store_true", help="Print the browser configuration schema and exit")
    parser.add_argument("--strict-schema", action="store_true", help="Also check JSON Schema (recommended for generated configs)")
    args = parser.parse_args()
    if args.schema:
        print(json.dumps(schema("trainer"), indent=2)); return
    if args.config is None: parser.error("config is required unless --schema is used")
    try:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or not isinstance(cfg.get("model"), dict):
            raise ValueError("YAML must contain a model mapping")
        if trainer_mode:
            trainer = cfg.setdefault("trainer", {})
            if not isinstance(trainer,dict):
                raise ValueError("trainer must be a mapping")
            mode=trainer.get("mode",trainer_mode)
            if ("trainer-staticv4" if mode=="trainer0-staticv4" else mode) != trainer_mode:
                raise ValueError("Trainer command conflicts with trainer.mode")
            trainer["mode"] = trainer_mode
        if args.strict_schema:
            validate_config("trainer", cfg)
        from .core.contracts import MODELS, migrate_model
        migrate_model(cfg["model"])
        from ._training.config import resolve_config
        m = cfg["model"]
        arch = str(m.get("architecture", "")).lower()
        inferred = MODELS[arch][2] if arch in MODELS else next((v[2] for v in MODELS.values() if v[1] == m.get("class")), None)
        if args.layout is None and inferred is None:
            raise ValueError("Specify --layout static or --layout flex for a custom model")
        flex = inferred if args.layout is None else args.layout == "flex"
        if inferred is not None and flex != inferred:
            raise ValueError("--layout conflicts with model architecture")
        resolved = resolve_config(cfg, flex)
        if args.check_config:
            print(yaml.safe_dump(resolved, sort_keys=False)); return
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if flex:
        from .b_training_flex import run
    else:
        from .b_training import run
    run(cfg)


if __name__ == "__main__":
    main()
