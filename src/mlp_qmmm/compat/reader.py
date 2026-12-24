from pathlib import Path
import json, torch, numpy as np
from torch.nn.utils.rnn import pad_sequence
from ..contracts.models import LEVELS
from ..artifacts.io import save

V4 = "eie-egnn-v04"
V5 = "eie-egnn-v05"


def preset(name, level):
    cfg = json.loads((Path(__file__).parent / "base.json").read_text())
    patch = LEVELS[level - 1]
    for k, v in patch["model"].items():
        cfg["model"].setdefault(k, {}).update(v)
    cfg["electronic"].update(patch["electronic"])
    return cfg


def choice(*values):
    return dict(enum=list(values))


B = dict(type="boolean")
N = dict(type="number", minimum=0)
P = dict(type="number", exclusiveMinimum=0)
I = dict(type="integer", minimum=1)
U = dict(
    energy_unit=choice("hartree", "eV", "kcal/mol"),
    gradient_unit=choice("hartree/bohr", "eV/angstrom", "kcal/mol/angstrom"),
    coordinate_unit=choice("angstrom", "bohr"),
    input_gradient_type=choice("gradient", "force"),
)


def embedded(c):
    return any(s["environment"] == "embedded" for s in c["data"])


def dimensions(m):
    return preset(V4, m["level"])["model"]["descriptor"]


def build(c):
    m = c["model"]
    if m["architecture"] == V5:
        from ..architectures.eie_egnn_v5_static import AngularModel

        return AngularModel(dimensions(m), m, embedded(c))
    from .v5 import EIEGNNEquivariant

    cfg = preset(V4, m["level"])
    cfg["trainer"]["species"] = m["species"]
    cfg["model"]["n_types"] = len(m["species"])
    cfg["model"]["descriptor"]["rc"] = m["cutoff"]
    cfg["model"]["md_stability"].update(repulsion=m["core"], pair_readout=m["core"])
    cfg["electronic"].update(
        coordination=m["coordination"],
        ligand_species=[8],
        reference_cn=6.0,
        predict_charge=m["charge"] != "off",
        projection=m["charge"],
        charge_feedback=m["feedback"],
    )
    return EIEGNNEquivariant(cfg)


"""Read one graph per NPZ. Store metadata separately from coordinates."""

import glob, hashlib


HA = 27.211386245988
A = 0.529177210903
EV = 23.06054783


def read(path, src, c):
    with np.load(path, allow_pickle=False) as f:

        def meta(k, default=None):
            v = f[k].item() if k in f else src.get(k, default)
            if v is None or (k in src and src[k] != v):
                raise ValueError("Missing or conflicting " + k)
            return v

        def arr(k, shape):
            a = f[k].astype(np.float64)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid " + k)
            return a

        units = {k: meta(k) for k in U}
        for k in U:
            if units[k] not in U[k]["enum"]:
                raise ValueError("Unsupported " + k)
        e = {"hartree": HA, "eV": 1.0, "kcal/mol": 1 / EV}[units["energy_unit"]]
        g = {"hartree/bohr": HA / A, "eV/angstrom": 1.0, "kcal/mol/angstrom": 1 / EV}[
            units["gradient_unit"]
        ] * (-1 if units["input_gradient_type"] == "force" else 1)
        r = A if units["coordinate_unit"] == "bohr" else 1.0
        z = f["qm_Z"]
        n = len(z)
        if (
            not n
            or z.shape != (n,)
            or z.dtype.kind not in "iu"
            or min(z) < 1
            or max(z) > 118
        ):
            raise ValueError("Invalid qm_Z")
        ids = f["qm_idx"] if "qm_idx" in f else np.array([], int)
        if "qm_idx" in f and (
            ids.shape != (n,)
            or ids.dtype.kind not in "iu"
            or min(ids) < 1
            or len(set(ids)) != n
        ):
            raise ValueError("Invalid qm_idx")
        state = [meta("formal_charge"), meta("multiplicity")]
        if any(type(i) != int for i in state) or state[1] < 1:
            raise ValueError("Invalid electronic state")
        label = meta("E_high") * e
        if not np.isfinite(label):
            raise ValueError("Nonfinite energy")
        iso = src["environment"] == "isolated"
        j = 0 if iso and "mm_Q" not in f else len(f["mm_Q"])
        if iso and (j or ("mm_coords" in f and f["mm_coords"].size)):
            raise ValueError("Isolated labels must exclude MM")
        if not iso and not j:
            raise ValueError("Embedded source requires MM sites")
        info = dict(
            z=z.tolist(),
            ids=ids.tolist(),
            state=state,
            energy=float(label),
            system=str(src.get("system", meta("system_id", "default"))),
            window=str(
                meta("window_id", "" if c["train"]["split"] == "random" else None)
            ),
            parent=str(meta("parent_id", str(path))),
            method=str(meta("source_method", "unknown")),
            units=units,
        )
        data = dict(
            x=arr("qm_coords", (n, 3)) * r,
            y=arr("mm_coords", (j, 3)) * r if j else np.empty((0, 3)),
            q=arr("mm_Q", (j,)) if j else np.empty(0),
        )
        if j and "mm_type" in f and (arr("mm_type", (j,)) <= 0).any():
            raise ValueError("Remove padded MM rows from NPZ")
        if c["loss"]["qm_grad"]:
            data["qm_grad"] = arr("qm_grad_high", (n, 3)) * g
        if c["loss"]["mm_grad"] and j:
            data["mm_grad"] = arr("mm_grad_high", (j, 3)) * g
        if c["loss"]["charge"]:
            q = arr("qm_Q", (n,))
            if abs(q.sum() - state[0]) > 1e-3 or (
                "qm_Q_mask" in f and not f["qm_Q_mask"].all()
            ):
                raise ValueError("Invalid or incomplete charge labels")
            data["charge"] = q
        return info, data


class Frames:
    def __init__(self, c):
        self.c = c
        self.files = []
        self.info = []
        seen = set()
        digest = hashlib.sha256()
        for src in c["data"]:
            paths = sorted(glob.glob(src["path"], recursive=True))
            if not paths:
                raise ValueError("No files for " + src["path"])
            for name in paths:
                path = Path(name).resolve()
                if path in seen:
                    raise ValueError("Duplicate source " + name)
                seen.add(path)
                try:
                    info, _ = read(path, src, c)
                except (KeyError, ValueError, TypeError, IndexError) as e:
                    raise ValueError(f"{name}: {e}") from e
                digest.update(
                    str(path).encode() + hashlib.sha256(path.read_bytes()).digest()
                )
                self.files.append((path, src))
                self.info.append(info)
        self.digest = digest.hexdigest()
        if len({i["method"] for i in self.info}) > 1:
            raise ValueError("Mixed energy targets. Use separate runs.")
        m = c["model"]
        vocab = sorted({k for i in self.info for k in i["z"]})
        if not set(vocab) <= set(m.setdefault("species", vocab)):
            raise ValueError("Species missing from configured vocabulary")
        same = len({tuple(i["z"]) for i in self.info}) == 1
        if m["layout"] == "auto":
            m["layout"] = "static" if same else "flex"
        if m["layout"] == "static" and not same:
            raise ValueError("Static layout requires same ordered species")

    def __getitem__(self, i):
        return self.info[i], read(*self.files[i], self.c)[1]


def counts(row, species):
    return [row["z"].count(k) for k in species]


def offset(row, species, ref):
    return float(np.dot([1] + counts(row, species), ref))


"""Packed graph-local execution. No all-system pair matrix."""


def packed(model, x, ch, y, q, mask, qm_batch, mm_batch, state):
    rows = []
    qs = []
    ms = []
    for i in range(len(state)):
        a, b = torch.where(qm_batch == i)[0], torch.where(mm_batch == i)[0]
        if not len(a):
            raise ValueError("Empty QM graph")
        qs.append(a)
        ms.append(b)
        rows.append(
            model(
                x[a][None],
                ch[a],
                y[b][None],
                q[b][None],
                mask[b][None],
                state[i : i + 1],
                False,
            )
        )
    qi, mi = torch.cat(qs), torch.cat(ms)
    if len(qi) != len(x) or len(mi) != len(y):
        raise ValueError("Batch index outside state table")
    out = {}
    for key in rows[0]:
        if key in ("qm_grad", "qm_Q", "mm_grad"):
            indices = mi if key == "mm_grad" else qi
            out[key] = torch.cat([r[key][0] for r in rows])[indices.argsort()]
        else:
            out[key] = torch.cat([r[key] for r in rows])
    return out


def batch(c, rows, ref, device):
    m = c["model"]

    def t(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)

    meta, frames = zip(*rows)
    state = t([[r["state"][0], r["state"][1] - 1] for r in meta])
    species = m["species"]
    ch = [t([species.index(z) for z in r["z"]], torch.long) for r in meta]
    xs = [t(f["x"]) for f in frames]
    ys = [t(f["y"]) for f in frames]
    qs = [t(f["q"]) for f in frames]
    masks = [torch.ones_like(q) for q in qs]

    def pad(a):
        return pad_sequence(a, batch_first=True)

    if m["layout"] == "static":
        args = (
            torch.stack(xs),
            torch.stack(ch),
            pad(ys),
            pad(qs),
            pad(masks),
            state,
            False,
        )
    else:

        def indices(seq):
            return torch.cat(
                [
                    torch.full((len(x),), i, device=device, dtype=torch.long)
                    for i, x in enumerate(seq)
                ]
            )

        args = (
            torch.cat(xs),
            torch.cat(ch),
            torch.cat(ys),
            torch.cat(qs),
            torch.cat(masks),
            indices(xs),
            indices(ys),
            state,
        )
    target = dict(energy=t([[r["energy"] - offset(r, species, ref)] for r in meta]))
    for k in ["qm_grad", "mm_grad", "charge"]:
        if c["loss"][k]:
            vals = [
                t(f[k]) if k in f else torch.empty((0, 3), device=device)
                for f in frames
            ]
            target[k] = torch.cat(vals)
    return args, target


def predict(model, c, args):
    if c["model"]["layout"] == "flex":
        return packed(model, *args)
    return model(*args)


def losses(c, args, target, out):
    errors = {}
    for key, w in c["loss"].items():
        if not w or not target[key].numel():
            continue
        p = out["qm_Q" if key == "charge" else key]
        if key == "mm_grad" and p.ndim == 3:
            p = p[args[4] > 0]
        diff = p.reshape_as(target[key]) - target[key]
        errors[key] = diff.square()
    if not errors:
        raise ValueError("Batch without active labels")
    return sum(c["loss"][k] * d.mean() for k, d in errors.items()), errors


def epoch(model, c, f, idx, ref):
    model.eval()
    t = c["train"]
    sums = {}
    sizes = {}
    max_charge_error = 0.0
    for i in range(0, len(idx), t["batch_size"]):
        rows = [f[j] for j in idx[i : i + t["batch_size"]]]
        args, target = batch(c, rows, ref, t["device"])

        out = predict(model, c, args)
        if "qm_Q" in out:
            sums_q = out["qm_Q"].detach()
            if sums_q.ndim == 1:
                sums_q = torch.zeros(len(rows), device=sums_q.device).index_add_(
                    0, args[5], sums_q
                )
            else:
                sums_q = sums_q.sum(1)
            true_q = sums_q.new_tensor([meta["state"][0] for meta, _ in rows])
            max_charge_error = max(
                max_charge_error, float((sums_q - true_q).abs().max())
            )
        loss, err = losses(c, args, target, out)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        for k, d in err.items():
            sums[k] = sums.get(k, 0.0) + d.detach().sum()
            sizes[k] = sizes.get(k, 0) + d.numel()
    mse = {k: float(v) / sizes[k] for k, v in sums.items()}
    return dict(
        max_charge_sum_error_e=(
            max_charge_error if c["model"]["charge"] != "off" else None
        ),
        rmse={k: v**0.5 for k, v in mse.items()},
        score=sum(v * c["loss"][k] for k, v in mse.items()),
    )


def analyze08(root, which, device, split, dest, level):
    if which == "auto":
        which = "best" if (root / "test.json").is_file() else "latest"
    paths = (
        ["last.pt", "best.pt"]
        if which == "latest"
        else ["best.pt"]
        if which == "best"
        else [which]
    )
    path = next((root / n for n in paths if (root / n).is_file()), None)
    if path is None:
        raise ValueError("No versioned 0.8 checkpoint found")
    s = torch.load(path, map_location="cpu", weights_only=True)
    sig = s.get("signature", {})
    if sig.get("schema") != "0.8" or sig.get("implementation") not in (
        "angular.05",
        "electronic.04",
    ):
        raise ValueError(
            "Ambiguous historical weights. Use the original version for replay."
        )
    c = s["config"]
    if (
        c["model"]["architecture"]
        != {"angular.05": V5, "electronic.04": V4}[sig["implementation"]]
    ):
        raise ValueError("Historical architecture mismatch")
    c["train"].update(device=device, batch_size=[1, 4, 16, 32, 64][level - 1])
    frames = Frames(c)
    if frames.digest != s["digest"]:
        raise ValueError("Historic data mismatch")
    net = build(c)
    net.load_state_dict(s["weights"])
    ids = list(range(len(frames.info))) if split == "all" else s["split"][split]
    report = dict(
        checkpoint=str(path),
        epoch=s["epoch"],
        signature=sig,
        **epoch(net, c, frames, ids, s["reference"]),
    )
    save(dest / "report.json", report)
    print(report["rmse"])
    return report
