"""Core: contracts implementation."""
from __future__ import annotations




STATIC_INPUTS = ("qm_coords", "atom_types", "mm_coords", "mm_Q", "mm_type")


FLEX_INPUTS = STATIC_INPUTS + ("qm_batch", "mm_batch", "num_graphs")


MODELS = {
    "dpmm": ("dp_qmmm_implicit", "DeepPotMM", False),
    "egnn": ("painn_mm", "PAiNNMMEquivariant", False),
    "dpmm_flex": ("dpmm_flex", "DeepPotMMFlex", True),
    "egnn_flex": ("painn_mm_flex", "PAiNNMMEquivariantFlex", True),
}


ENERGY_NAMES = {"energy", "dE"}


EPS_ESP = 1e-12  # matches canonical adapter targets


def target_key(name: str, mode: str) -> str:
    """Never substitute high/low/delta labels for one another implicitly."""
    level = "diff" if mode.startswith("diff") else mode.split("_")[0]
    if name in ENERGY_NAMES:
        if name == "dE" and level != "diff":
            raise ValueError("dE loss requires a diff energy_mode; use energy for high/low")
        return "energy"
    for region in ("qm", "mm"):
        delta = region + "_dgrad"
        general = region + "_grad"
        mapping = {"diff": delta, "high": general + "_high", "low": general + "_low"}
        if name == general:
            return mapping[level]
        if name in mapping.values():
            if name != mapping[level]:
                raise ValueError(f"{name} conflicts with energy_mode={mode}; expected {mapping[level]}")
            return name
    esp = {"diff": "mm_espgrad_d", "high": "mm_espgrad_high", "low": "mm_espgrad_low"}
    if name in ("mm_espgrad", "mm_esp_grad"):
        return esp[level]
    if name in esp.values():
        if name != esp[level]:
            raise ValueError(f"{name} conflicts with energy_mode={mode}; expected {esp[level]}")
    return name


def prediction_key(pred: dict, name: str) -> str:
    if name in pred:
        return name
    if name in ("mm_espgrad", "mm_esp_grad") and "mm_espgrad_d" in pred:
        return "mm_espgrad_d"
    if name in ENERGY_NAMES:
        for alias in ("energy", "dE"):
            if alias in pred:
                return alias
    raise KeyError(f"Model does not return requested loss key {name!r}; available: {list(pred)}")


def region_key(key: str) -> str | None:
    if key == "atom_types" or key.startswith("qm_"):
        return "qm"
    if key.startswith("mm_"):
        return "mm"
    return None
