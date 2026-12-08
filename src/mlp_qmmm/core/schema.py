"""Backend-owned configuration schemas, shared with static website builds."""
from copy import deepcopy
from functools import lru_cache
from importlib.resources import files
import json

@lru_cache(maxsize=2)
def _load(kind):
    if kind not in ("trainer", "tester"):
        raise ValueError(f"Unknown configuration kind: {kind}")
    return json.loads(files("mlp_qmmm").joinpath(kind + "_config_schema.json").read_text(encoding="utf-8"))


def schema(kind):
    return deepcopy(_load(kind))


def validate_config(kind, config):
    from jsonschema import Draft202012Validator
    errors = list(Draft202012Validator(_load(kind)).iter_errors(config))
    if errors:
        raise ValueError("; ".join(f"{'.'.join(map(str,e.absolute_path)) or 'root'}: {e.message}" for e in errors))


def schema_defaults(node):
    """Defaults of explicit fields only; conditional branches are resolved by their owner."""
    if "default" in node:
        return deepcopy(node["default"])
    if "properties" in node:
        return {k: schema_defaults(v) for k,v in node["properties"].items() if "default" in v or "properties" in v}
    raise ValueError("No default defined")
