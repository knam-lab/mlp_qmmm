from copy import deepcopy
from ..contracts.models import settings
from ..contracts.plugins import trainers


def merge(base, user, path=""):
    for k, v in user.items():
        if k not in base:
            raise ValueError("Unknown setting " + path + k)
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ValueError(path + k + " requires a mapping")
            merge(base[k], v, path + k + ".")
        else:
            base[k] = v
    return base


def preset(name="dpmm-static", level=3, legacy=False):
    return dict(
        version="0.9",
        data=[
            dict(
                adapter="numpyfolder",
                path="dataset/*.npz",
                system="",
                energy_unit="auto",
                gradient_unit="auto",
                coordinate_unit="auto",
                input_gradient_type="auto",
            )
        ],
        processing=dict(
            storage="ram",
            workers=1,
            cache_mb=128,
            save_processed=None,
            save_npz=False,
            stop_after=None,
            energy_outlier=not legacy,
            grad_outlier=not legacy,
            de_outlier=False,
            fence=3.5,
            split="random",
            seed=42,
            energy_mode="high" if legacy else "high_demean",
            pair_budget=0,
        ),
        model=settings(name, level),
        losses=dict(energy=1.0, qm_grad_high=10.0, mm_espgrad_high=10.0),
        loss_types={},
        weight_schedule=dict(enabled=True, w_grad_max=100.0, w_ene=1.0),
        trainer=dict(
            name="trainer-legacy" if legacy else "trainer-" + name.split("-")[-1],
            epochs=500,
            batch_size=16,
            device="auto",
            output="runs/experiment",
            grad_clip=5.0,
            early_stopping=dict(patience=20 if legacy else 50),
            threads=1,
            pin_memory=legacy,
            accumulate=1,
            uncertainty=legacy,
        ),
        optim=dict(
            algorithm="adam" if legacy else "adamw",
            lr=0.0005,
            weight_decay=0.0,
            schedule="plateau" if legacy else "exponential_restart",
            **(
                {}
                if legacy
                else dict(
                    factor=0.99,
                    min_lr=1e-6,
                    restart_patience=20,
                    max_restarts=3,
                    reset_patience_on_restart=True,
                )
            ),
        ),
        initialization=dict(
            mode="fresh", checkpoint=None, freeze=[], lr_groups=[], allow_partial=False
        ),
    )


def resolve(raw):
    u = deepcopy(raw)
    if str(u.get("version")) != "0.9":
        raise ValueError(
            'Specify version "0.9". Historical aliases are ambiguous. Use an explicit v0.9 template.'
        )
    u["version"] = "0.9"
    cleanup = u.get("processing", {}).get("stop_after") == "cleanup"
    model = u.get("model", {})
    name = model.get("architecture", "dpmm-static" if cleanup else "")
    key = u.get("trainer", {}).get("name", "trainer-" + name.split("-")[-1])
    old = key == "trainer-legacy"
    base = preset(name, model.get("level", 3), old)
    spec = trainers()[key]
    base["trainer"].update(spec.defaults)
    base["loss_types"] = u.pop("loss_types", {})
    if "losses" in u:
        base["losses"] = u.pop("losses")
    if old:
        base["legacy_options"] = u.pop("legacy_options", {})
    c = merge(base, u)
    t, o, p = c["trainer"], c["optim"], c["processing"]
    if (
        p["cache_mb"] < 1
        or p["pair_budget"] < 0
        or p["fence"] < 0
        or p["workers"] < 1
        or p["storage"] not in ("ram", "disk")
        or p["split"] not in ("random", "window", "system")
        or p["energy_mode"] not in ("high", "high_demean", "delta")
        or p["stop_after"] not in (None, "cleanup")
    ):
        raise ValueError("Invalid processing options")
    if not c["data"] or not isinstance(c["data"], list):
        raise ValueError("Specify one or more data sources")
    for src in c["data"]:
        if "path" not in src:
            raise ValueError("Missing data path")
        if src.get("adapter") in (
            None,
            "numpyfolder",
            "numpy_folder",
            "numpy",
            "charmmmndo97",
            "charmmmndo97mts",
            "processed",
        ):
            bad = set(src) - set(
                "path adapter system window energy_unit gradient_unit coordinate_unit input_gradient_type formal_charge multiplicity aliases".split()
            )
            if bad:
                raise ValueError("Unknown data settings " + str(bad))
    if cleanup:
        return c
    if set(c["loss_types"]) - set(c["losses"]) or set(c["loss_types"].values()) - {
        "mse",
        "mae",
        "huber",
    }:
        raise ValueError("loss_types maps active keys to mse, mae or huber")
    if min(c["weight_schedule"]["w_ene"], c["weight_schedule"]["w_grad_max"]) <= 0:
        raise ValueError("Expected positive schedule weights")
    if o["weight_decay"] < 0:
        raise ValueError("Negative weight decay")
    if name.split("-")[-1] not in spec.layouts:
        raise ValueError("Incompatible layout for " + key)
    if (
        min(
            t["epochs"],
            t["batch_size"],
            t["threads"],
            t["accumulate"],
            t["early_stopping"]["patience"],
            t["grad_clip"],
            o["lr"],
        )
        <= 0
    ):
        raise ValueError("Expected positive training controls")
    mode = c["initialization"]["mode"]
    if mode not in ("fresh", "resume", "pretrained", "finetune"):
        raise ValueError("Unknown initialization")
    if old:
        if (
            name != "dpmm-static"
            or o["algorithm"] != "adam"
            or o["schedule"] not in ("plateau", "onecycle", "exponential", "mixed")
            or mode != "fresh"
            or p["storage"] != "ram"
            or p["split"] != "random"
            or t["accumulate"] != 1
            or len(c["data"]) != 1
            or not c["weight_schedule"]["enabled"]
            or p["pair_budget"]
        ):
            raise ValueError(
                "Not available in legacy replay. Use trainer-static or the original legacy profile."
            )
    else:
        if o["algorithm"] not in ("adam", "adamw") or o["schedule"] not in (
            "constant",
            "exponential",
            "exponential_restart",
        ):
            raise ValueError("Unsupported modern optimizer or scheduler")
        if (
            not 0 < o["factor"] <= 1
            or not 0 <= o["min_lr"] <= o["lr"]
            or o["restart_patience"] < 1
            or o["max_restarts"] < 0
        ):
            raise ValueError("Invalid scheduler controls")
    if mode == "resume" and not spec.recovery:
        raise ValueError("Trainer cannot resume")
    if mode in ("finetune", "pretrained") and not c["initialization"]["checkpoint"]:
        raise ValueError("Set initialization.checkpoint")
    if (
        c["initialization"]["freeze"] or c["initialization"]["lr_groups"]
    ) and mode != "finetune":
        raise ValueError("freeze requires finetune mode")
    if "-v5-" in name:
        m = c["model"]
        if m["charge"] == "off" and m["feedback"]:
            raise ValueError("Disable feedback with charge off")
        if m["charge"] != "off" and not m["feedback"] and "qm_Q" not in c["losses"]:
            raise ValueError("Enable charge feedback or charge supervision")
        if (
            m["charge"] not in ("learned", "uniform", "off")
            or m["kernel"] not in ("moments", "explicit")
            or m["response"] not in ("difference", "single")
            or m["chunk"] < 1
        ):
            raise ValueError("Invalid V5 configuration")
    return c
