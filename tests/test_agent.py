"""Exercise the actual NPZ -> model -> acquisition -> transfer path."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_trainers import cfg_for, sample

from mlp_qmmm import api


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = []
        for name in ("train", "probe", "labels"):
            folder = root / name
            folder.mkdir()
            for i in range(12):
                d = sample(i + (0 if name == "train" else 40), 4, 4, False)
                if name == "probe":
                    d = {
                        k: v
                        for k, v in d.items()
                        if "grad" not in k and not k.startswith("E_")
                    }
                f = folder / f"{i:02}.npz"
                np.savez(f, **d, window_id=i % 3, trajectory_id=i % 4, frame_id=i)
                if name == "train":
                    paths.append(f)
        assert api.profile(dict(input=str(root / "probe/*.npz")))["frames"] == 12
        for arch in api.MODELS:
            cfg = api.recommend(
                dict(
                    input=str(root / "train/*.npz"),
                    out_dir=str(root / "rec"),
                    architecture=arch,
                    level="low",
                )
            )
            assert cfg["model"]["architecture"] == arch
            assert cfg["split"]["strategy"] == "grouped_trajectory"
            if arch == "eie-egnn-v04":
                cfg["trainer"].update(epochs=1, batch_size=4)
                api.train(cfg)
                split = json.loads((root / "rec/split_indices.json").read_text())
                assert (
                    sum(
                        len({int(Path(split["sources"][j]).stem) % 4 for j in split[k]})
                        for k in ["train", "val", "test"]
                    )
                    == 4
                )
        for arch in ("eie-egnn-v04", "dpmm-flex"):
            cfg = cfg_for(arch, paths, root / "a", mode="low_demean")
            cfg["trainer"].update(
                epochs=1,
                print_units="kcal/mol",
                mode="trainer-flexv4" if arch.endswith("flex") else "trainer-staticv4",
                gradient_norm_interval=1,
            )
            cfg["weighting"]["uncertainty"] = False
            cfg["model"]["md_stability"] = (
                dict(
                    enabled=True,
                    quintic_cutoff=True,
                    repulsion=False,
                    pair_readout=False,
                )
                if arch.startswith("eie")
                else {}
            )
            ens = api.ensemble(
                dict(training=cfg, seeds=[71, 72], out_dir=str(root / arch))
            )
            run = Path(ens["runs"][0])
            assert api.diagnose(dict(run_dir=str(run)))["task_cosines"]
            assert json.loads((run / "epoch_metrics.jsonl").read_text())["tasks"][0][
                "cosines"
            ]
            a = dict(
                input=str(root / "probe/*.npz"), runs=ens["manifest"], run_dir=str(run)
            )
            b = dict(
                a,
                budget=dict(limit=10, used=2, reserve=2),
                count=3,
                csv=str(root / (arch + ".csv")),
            )
            result = api.acquire(b)
            assert len({r["window_id"] for r in result["selected"]}) == 3
            assert result["selected"][0]["qm_std_max"] > 0
            try:
                api.acquire(dict(b, count=7))
            except ValueError:
                pass
            else:
                raise AssertionError("Budget overrun")
            lab = dict(a, input=str(root / "labels/*.npz"))
            assert len(api.compare(lab)["metrics"]) == 2
            assert (
                sum(
                    r["count"]
                    for r in api.calibrate(
                        dict(lab, error_threshold=0.1, edges=[0.01, 0.1])
                    )["bins"]
                )
                == 12
            )
            small = dict(
                lab,
                input=str(root / "labels/00.npz"),
                scans=[dict(atoms=[0, 1], offsets=[-0.1, 0, 0.1])],
                script_parity=not arch.endswith("flex"),
            )
            result = api.validate(small)
            assert len(result["rows"][0]["scans"]) == 3
            limits = dict(
                energy_rmse=0,
                qm_component_rmse=0,
                qm_max=0,
                fd_error=1,
                symmetry_error=1,
            )
            if small["script_parity"]:
                limits.update(script_energy_error=1e-4, script_gradient_error=1e-4)
            assert len(api.predict(small)["qm_grad_eV_A"]) == 4
            assert api.review(dict(small, limits=limits))["failures"]
            cfg["input"] = sorted(map(str, (root / "labels").glob("*.npz")))
            cfg["adapter_kwargs"]["energy_mode"] = "high_demean"
            cfg["losses"] = {
                k.replace("_low", "_high"): v for k, v in cfg["losses"].items()
            }
            cfg["trainer"].update(
                out_dir=str(root / (arch + "_ft")),
                pretrained_from=str(run / "ckpt.pt"),
                refit_reference=True,
            )
            api.finetune(cfg)
            print("PASS agent", arch)


if __name__ == "__main__":
    main()
