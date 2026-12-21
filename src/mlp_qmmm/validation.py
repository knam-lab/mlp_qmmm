"""Model probes for one canonical physical frame at a time."""

import json

import numpy as np

from ._evaluation.artifacts import load_run
from ._evaluation.inference import forward
from .core.contracts import prediction_key
from .core.data import FrameDataset, collate_flex, collate_static
from .core.geometry import prepare_batch
from .core.normalization import reference_for
from .profiling import files, read_frame


class Predictor:
    def __init__(self, run, device="cpu", source="state_dict"):
        args = dict(
            run_dir=run,
            device=device,
            model_source=source,
            model_file=None,
            normalization=None,
            allow_custom_model=False,
        )
        (
            root,
            io,
            cfg,
            self.model,
            self.device,
            self.flex,
            self.inputs,
            self.norm,
            self.path,
            _,
        ) = load_run(args)
        self.cfg = {**cfg, "losses": {}, "masks": {}}
        self.species = io["species"]
        self.center = cfg["trainer"]["center"]
        line = root / "lineage.json"
        self.seq = json.loads(line.read_text()).get("qm_Z") if line.exists() else None
        self.level = self.norm["mode"].split("_")[0]

    def __call__(self, f):
        if self.seq is not None and list(f["qm_Z"]) != self.seq:
            raise ValueError("Static QM ordering differs from training")
        if set(f["qm_Z"]) - set(self.species):
            raise ValueError("Unseen QM species")
        eps = self.cfg["adapter_kwargs"].get("mm_charge_zero_eps", 0.0)
        if eps >= 0:
            f = {
                **f,
                "mm_type": np.where(abs(f["mm_Q"]) <= eps, 0.0, f["mm_type"]).astype(
                    np.float32
                ),
            }
        sample = FrameDataset([dict(f)], self.species, self.cfg, self.flex)[0]
        batch = (collate_flex if self.flex else collate_static)([sample])
        b = prepare_batch(batch, self.device, center=self.center, rotate=False)
        out = forward(self.model, b, self.inputs, compute_mm_esp=False)

        def value(k):
            return (
                out[prediction_key(out, k)].detach().cpu().numpy().astype(float)
                * self.norm["scale_eV"]
            )

        e = value("energy").item() + reference_for(f, self.norm)
        result = (e, value("qm_grad").reshape(-1, 3), value("mm_grad").reshape(-1, 3))
        if not all(np.isfinite(x).all() for x in result):
            raise FloatingPointError("Nonfinite model output")
        return result


def check_frame(p, f, c):
    e, q, m = p(f)
    sym = {}
    r = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    for name, mat, shift in [
        ("rotation", r, 0),
        ("translation", np.eye(3), [1.3, -0.2, 0.7]),
    ]:
        en, qn, mn = p(
            {
                **f,
                "qm_coords": f["qm_coords"] @ mat + shift,
                "mm_coords": f["mm_coords"] @ mat + shift,
            }
        )
        sym[name] = dict(
            dE=abs(en - e),
            max_dgrad=max(
                float(np.max(abs(x - y @ mat), initial=0))
                for x, y in [(qn, q), (mn, m)]
            ),
        )
    probes = []
    for key, g in [("qm_coords", q), ("mm_coords", m)]:
        if not len(g) or (key == "mm_coords" and not f["mm_type"].any()):
            continue
        atom, axis = map(int, np.unravel_index(np.argmax(abs(g)), g.shape))
        if key == "mm_coords" and not f["mm_type"][atom]:
            atom = int(np.flatnonzero(f["mm_type"])[0])
        for h in c.get("steps", [0.01, 0.003, 0.001]):
            if not np.isfinite(h) or h <= 0:
                raise ValueError("Invalid displacement")

            def displaced(d):
                x = f[key].astype(float)
                x[atom, axis] += d
                return p({**f, key: x})[0]

            a, b = displaced(h), displaced(-h)
            fd = (a - b) / (2 * h)
            probes.append(
                dict(
                    region=key,
                    atom=atom,
                    axis=axis,
                    h=h,
                    fd=fd,
                    analytic=g[atom, axis],
                    error=abs(fd - g[atom, axis]),
                    curvature=(a + b - 2 * e) / h**2,
                )
            )
    scans = []
    for s in c.get("scans", []):
        i, j = s["atoms"]
        x = f["qm_coords"].astype(float)
        if min(i, j) < 0 or i == j or max(i, j) >= len(x):
            raise ValueError("Invalid QM scan pair")
        unit = x[i] - x[j]
        length = np.linalg.norm(unit)
        if not length:
            raise ValueError("Coincident scan atoms")
        unit /= length
        for d in s["offsets"]:
            if length + d <= 0:
                raise ValueError("Scan crosses zero distance")
            y = x.copy()
            y[i] += unit * d / 2
            y[j] -= unit * d / 2
            en, grad, _ = p({**f, "qm_coords": y})
            scans.append(
                dict(
                    pair=[i, j],
                    r=length + d,
                    dE=en - e,
                    radial_force=-0.5 * (grad[i] - grad[j]) @ unit,
                )
            )
    return dict(symmetry=sym, probes=probes, scans=scans)


def validate(c):
    p = Predictor(c["run_dir"], c.get("device", "cpu"))
    script = (
        Predictor(c["run_dir"], p.device, "torchscript")
        if c.get("script_parity")
        else None
    )
    rows = []
    for path in files(c):
        f, meta = read_frame(path, c.get("units", {}))
        row = {**meta, **check_frame(p, f, c)}
        if script:
            row["script_error"] = [
                float(np.max(abs(x - y), initial=0)) for x, y in zip(p(f), script(f))
            ]
        rows.append(row)
    return dict(
        rows=rows, precision="float32", units="eV, angstrom", production_approved=False
    )
