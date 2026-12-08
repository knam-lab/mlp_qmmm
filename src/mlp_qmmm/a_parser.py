"""Lazy adapter registry; adapter callables produce canonical frame dictionaries."""
from __future__ import annotations
import importlib
from collections.abc import Callable

_ADAPTERS: dict[str, Callable] = {}
_BUILTINS = {"numpy": "numpy_folder", "numpy_folder": "numpy_folder",
             "charmmmndo97mts": "charmmmndo97mts"}


def register_adapter(name: str, adapter: Callable) -> None:
    if not isinstance(name, str) or not name.strip() or not callable(adapter):
        raise ValueError("Expected nonempty adapter name and callable")
    _ADAPTERS[name] = adapter


def get_adapter(name: str) -> Callable:
    if name in _ADAPTERS:
        return _ADAPTERS[name]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Adapter name must be nonempty")
    module = _BUILTINS.get(name, name)
    full = module if "." in module else f"mlp_qmmm.a_input_types.{module}"
    try:
        importlib.import_module(full)
    except ModuleNotFoundError as exc:
        if exc.name == full:
            raise ValueError(f"Unknown adapter {name!r}; built-ins: {sorted(_BUILTINS)}") from exc
        raise
    if name not in _ADAPTERS:
        raise ValueError(f"{full} did not register {name!r}")
    return _ADAPTERS[name]
