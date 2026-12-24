"""A separately installable trainer and adapter. Replace fit with your own loop."""

from mlp_qmmm.contracts.plugins import TrainerSpec

SPEC = TrainerSpec(
    "custom-static",
    ("static",),
    "demo_plugin:fit",
    defaults={"example_max_atoms": 200},
    recovery=True,
)


def fit(ctx):
    from mlp_qmmm.trainers.static import fit as baseline

    if (
        max(r["nq"] for r in ctx.table.meta)
        > ctx.config["trainer"]["example_max_atoms"]
    ):
        raise ValueError("Increase trainer.example_max_atoms")
    return baseline(ctx)


def read(path, source):
    from mlp_qmmm.data.adapters.numpyfolder import read as frames

    for f in frames(path, source):
        f["demo_sum_Z"] = f["qm_Z"].sum()
        yield f
