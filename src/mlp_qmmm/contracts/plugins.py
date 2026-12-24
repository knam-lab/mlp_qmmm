from dataclasses import dataclass, field
from importlib.metadata import entry_points
from importlib import import_module


@dataclass(frozen=True)
class TrainerSpec:
    name: str
    layouts: tuple
    target: str
    defaults: dict = field(default_factory=dict)
    recovery: bool = False
    api: int = 1
    version: str = "1"
    capabilities: dict = field(default_factory=dict)

    def load(self):
        module, attr = self.target.split(":")
        return getattr(import_module(module), attr)


def trainers():
    specs = {}
    for key in ("static", "flex", "legacy"):
        name = "trainer-" + key
        specs[name] = TrainerSpec(
            name,
            ("static" if key == "legacy" else key,),
            f"mlp_qmmm.trainers.{key if key != 'legacy' else 'replay'}:fit",
            recovery=key != "legacy",
        )
    for ep in entry_points(group="mlp_qmmm.trainers"):
        spec = ep.load()
        if spec.name in specs or spec.api != 1 or spec.name != ep.name:
            raise ValueError("Invalid or duplicate trainer " + ep.name)
        specs[spec.name] = spec
    return specs
