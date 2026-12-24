import hashlib, json, os, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
from .adapters import sources
from .processing.fields import convert
from .processing.split import assign
from .table import Table


def prepare(c, dest):
    p = c["processing"]
    legacy = c["trainer"]["name"] == "trainer-legacy"
    if len(c["data"]) == 1 and c["data"][0].get("adapter") == "processed":
        t = Table(c["data"][0]["path"], p["storage"], cache_mb=p["cache_mb"])
        if p["save_npz"] or p["save_processed"]:
            raise ValueError(
                "Processed data are already saved. Disable save_processed and save_npz for reuse."
            )
        if legacy != t.settings["legacy"]:
            raise ValueError("Incompatible legacy split")
        for key in (
            "split",
            "seed",
            "energy_mode",
            "energy_outlier",
            "grad_outlier",
            "de_outlier",
            "fence",
        ):
            p[key] = t.settings[key]
        return t
    root = Path(p["save_processed"] or dest).resolve()
    if root.exists():
        raise FileExistsError(
            "Dataset already exists. Use adapter: processed to reuse " + str(root)
        )
    root.parent.mkdir(exist_ok=True, parents=True)
    methods = set()
    inferred_state = False
    rows = []
    schema = []
    lookup = {}
    seen = set()
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=root.parent) as td:
        tmp = Path(td) / "dataset"
        tmp.mkdir()
        with (tmp / "frames.bin").open("wb") as out:
            for src, fp, i, raw in sources(c["data"], p["workers"]):
                label = str(Path(fp).resolve()) + "#" + str(i)
                if label in seen:
                    raise ValueError("Duplicate frame " + label)
                seen.add(label)
                try:
                    f, state = convert(raw, src)
                    if not inferred_state and any(
                        k not in raw and k not in src
                        for k in ("formal_charge", "multiplicity")
                    ):
                        import warnings

                        warnings.warn(
                            "Missing formal_charge or multiplicity. Missing values default to Q=0 and M=1. Verify the capped QM state before training or export."
                        )
                        inferred_state = True
                except Exception as exc:
                    raise ValueError(f"{label}: {exc}") from exc

                def scalar(k, default=None):
                    return f[k].item() if k in f else default

                if "source_method" in f:
                    methods.add(str(scalar("source_method")))
                    if len(methods) > 1:
                        raise ValueError("Conflicting source_method labels")
                if p["energy_mode"] == "delta":
                    if "dE" not in f:
                        raise ValueError("Need dE or high and low energy")
                    f["energy"] = f["dE"]
                start = out.tell()
                fields = []
                for k, a in sorted(f.items()):
                    fields.append([k, a.dtype.str, list(a.shape), out.tell() - start])
                    b = a.tobytes()
                    out.write(b)
                    h.update(b)
                key = str(fields)
                if key not in lookup:
                    lookup[key] = len(schema)
                    schema.append(fields)
                topology = hashlib.sha256(
                    f["qm_Z"].astype("i8").tobytes()
                    + b"".join(
                        np.asarray(f.get(k, []), dtype="i8").tobytes()
                        for k in ("qm_idx", "qm_link_parent_qm", "qm_link_parent_mm")
                    )
                ).hexdigest()
                grad = (
                    float(np.median(np.linalg.norm(f["qm_grad_high"], axis=-1)))
                    if "qm_grad_high" in f
                    else None
                )
                rows.append(
                    dict(
                        id=label,
                        start=start,
                        bytes=out.tell() - start,
                        schema=lookup[key],
                        system=str(src.get("system") or scalar("system_id", "default")),
                        parent=str(scalar("parent_id", label)),
                        window=str(src.get("window", scalar("window_id", ""))),
                        state=state,
                        topology=topology,
                        nq=len(f["qm_Z"]),
                        nm=len(f["mm_Q"]),
                        energy=scalar("E_high"),
                        de=scalar("dE"),
                        grad=grad,
                    )
                )
        if not rows:
            raise ValueError("Empty dataset")
        assign(rows, p, legacy)
        if not legacy:
            parents = {}
            for r in rows:
                if (
                    r["split"] != "rejected"
                    and parents.setdefault((r["system"], r["parent"]), r["split"])
                    != r["split"]
                ):
                    raise ValueError("Parent crosses split boundary: " + r["parent"])
        settings = {
            k: p[k]
            for k in (
                "split",
                "seed",
                "energy_mode",
                "energy_outlier",
                "grad_outlier",
                "de_outlier",
                "fence",
            )
        }
        data = dict(
            version=1,
            frames=rows,
            schema=schema,
            settings=dict(settings, legacy=legacy),
            sources=c["data"],
        )
        h.update(json.dumps(data, sort_keys=True).encode())
        data["fingerprint"] = h.hexdigest()
        (tmp / "index.json").write_text(json.dumps(data))
        table = Table(tmp, "disk", False)
        report = {}
        for system in [None] + sorted(set(r["system"] for r in rows)):
            ids = [
                i for i, r in enumerate(rows) if system is None or r["system"] == system
            ]
            report[system or "__all__"] = dict(
                splits=dict(Counter(rows[i]["split"] for i in ids)),
                before=table.coverage(ids),
                after=table.coverage(
                    [i for i in ids if rows[i]["split"] != "rejected"]
                ),
            )
        (tmp / "data_map.json").write_text(json.dumps(report, indent=2))
        (tmp / "rejected.json").write_text(
            json.dumps([r for r in rows if r["split"] == "rejected"], indent=2)
        )
        if p["save_npz"]:
            folder = tmp / "npz"
            folder.mkdir()
            for i in table.indices("all"):
                frame = table[i]
                row = rows[i]
                frame.update(
                    energy_unit="eV",
                    gradient_unit="eV/angstrom",
                    coordinate_unit="angstrom",
                    input_gradient_type="gradient",
                    system_id=row["system"],
                    window_id=row["window"],
                    parent_id=row["parent"],
                    formal_charge=row["state"][0],
                    multiplicity=row["state"][1],
                    split_id=row["split"],
                )
                np.savez(folder / f"frame_{i:09d}.npz", **frame)
        del table
        os.rename(tmp, root)
    return Table(root, p["storage"], False, p["cache_mb"])
