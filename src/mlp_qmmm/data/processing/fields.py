import numpy as np

HA = 27.211386245988
A = 0.529177210903
K = 1 / 23.06054783


def convert(raw, src):
    f = {src.get("aliases", {}).get(k, k): np.asarray(v) for k, v in raw.items()}

    def get(k, default):
        val = f.get(k)
        if src.get(k) == "auto":
            return val.item() if val is not None else default
        if (
            val is not None
            and k in src
            and str(val.item()).lower() != str(src[k]).lower()
        ):
            raise ValueError("Conflicting " + k)
        return src.get(k, val.item() if val is not None else default)

    en = {"hartree": HA, "ev": 1.0, "kcal/mol": K}[get("energy_unit", "ev").lower()]
    dist = {"angstrom": 1.0, "bohr": A}[get("coordinate_unit", "angstrom").lower()]
    grad = {"hartree/bohr": HA / A, "ev/angstrom": 1.0, "kcal/mol/angstrom": K}[
        get("gradient_unit", "ev/angstrom").lower()
    ]
    grad *= dict(force=-1, gradient=1)[get("input_gradient_type", "gradient").lower()]
    for k in ("energy_unit", "gradient_unit", "coordinate_unit", "input_gradient_type"):
        f.pop(k, None)
    for k, alt in [
        ("E_high", "energy_high"),
        ("E_high", "energy"),
        ("mm_Q", "mm_charges"),
        ("qm_grad_high", "qm_grad"),
        ("mm_grad_high", "mm_grad"),
    ]:
        if k not in f and alt in f:
            f[k] = f.pop(alt)
    if "mm_Q" not in f:
        if "mm_coords" in f and f["mm_coords"].size:
            raise ValueError("Missing mm_Q")
        f.update(mm_coords=np.empty((0, 3)), mm_Q=np.empty(0))
    z = f["qm_Z"].reshape(-1)
    if "qm_idx" in f and (
        len(f["qm_idx"]) != len(z) or len(np.unique(f["qm_idx"])) != len(z)
    ):
        raise ValueError("Invalid qm_idx")
    if "qm_type" in f and (f["qm_type"] <= 0).any():
        raise ValueError("Remove QM padding before import")
    if not len(z) or z.dtype.kind not in "iu" or (z < 1).any() or (z > 118).any():
        raise ValueError("Invalid qm_Z")
    f["qm_Z"] = z
    q = f["mm_Q"] = f["mm_Q"].reshape(-1)
    mask = f["mm_type"] = f.get("mm_type", np.ones(len(q))).reshape(len(q))
    for region, n in [("qm", len(z)), ("mm", len(q))]:
        key = region + "_coords"
        f[key] = f[key].reshape(n, 3) * dist
        for k in list(f):
            if k.startswith(region + "_") and "grad" in k:
                f[k] = f[k].reshape(n, 3) * grad
    for k in ("E_high", "E_low", "dE", "energy"):
        if k in f:
            f[k] = f[k].astype(float).reshape(1) * en
    if "E_high" in f:
        f["energy"] = f["E_high"]
        if "E_low" in f:
            f["dE"] = f["E_high"] - f["E_low"]
    active = (q != 0) & (mask > 0)
    for suffix in ("high", "low"):
        g = "mm_grad_" + suffix
        if g in f and "mm_espgrad_" + suffix not in f:
            f["mm_espgrad_" + suffix] = np.divide(
                f[g], q[:, None], out=np.zeros_like(f[g]), where=active[:, None]
            )
    for key in ("qm_grad", "mm_grad", "mm_espgrad"):
        if key + "_low" in f and key + "_high" in f:
            f[key.replace("grad", "dgrad")] = f[key + "_high"] - f[key + "_low"]
    if "qm_Q" in f:
        f["qm_Q"] = f["qm_Q"].reshape(len(z))
    if "mm_esp" in f:
        f["mm_esp"] = f["mm_esp"].reshape(len(q)) * en
    if "N_qm" in f and f["N_qm"].item() != len(z):
        raise ValueError("N_qm mismatch")
    if "N_mm" in f and f["N_mm"].item() < len(q) and "mm_type" not in raw:
        raise ValueError("Padded MM arrays need mm_type")
    for key, v in f.items():
        if v.dtype.kind not in "iufbUS" or (
            v.dtype.kind == "f" and not np.isfinite(v).all()
        ):
            raise ValueError("Invalid values in " + key)
    state = [get("formal_charge", 0), get("multiplicity", 1)]
    if any(int(x) != x for x in state) or state[1] < 1:
        raise ValueError("Invalid charge/multiplicity")
    return f, list(map(int, state))
