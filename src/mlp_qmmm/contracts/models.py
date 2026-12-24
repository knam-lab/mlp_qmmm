import json
from pathlib import Path
from importlib import import_module
from copy import deepcopy

LEVELS = json.loads((Path(__file__).parents[1] / "presets/levels.json").read_text())
FAMILIES = {
    "dpmm": "DeepPotMM",
    "eie-egnn": "PAiNNMMEquivariant",
    "eie-egnn-v5": "AngularModel",
}
IDS = [f + "-" + mode for f in FAMILIES for mode in ["static", "flex"]]
INPUTS = ["qm_coords", "atom_types", "mm_coords", "mm_Q", "mm_type"]


def settings(name, level):
    if name not in IDS or type(level) != int or level not in range(1, 6):
        raise ValueError("Expected a v0.9 architecture ID and level 1–5")
    d = deepcopy(LEVELS[level - 1]["model"])
    m = dict(architecture=name, level=level, species=[])
    if name.startswith("dpmm"):
        a = [8, 16, 24, 32, 48][level - 1]
        h = [48, 96, 160, 240, 320][level - 1]
        m.update(
            descriptor=dict(neuron=[a, 2 * a, 4 * a], axis_neuron=4),
            esp=dict(neuron=[a // 2, a, 2 * a], axis_neuron=4),
            fitting_net=dict(neuron=[h] * 3),
        )
    elif "-v5-" in name:
        m.update(
            descriptor=d["descriptor"],
            core=True,
            charge="learned",
            feedback=True,
            cutoff=6.0,
            angular=True,
            kernel="moments",
            response="single",
            chunk=256,
        )
    else:
        m.update(
            descriptor=dict(
                **d["descriptor"],
                rc=6.0,
                kmax=0,
                act="tanh",
                radial_basis="gaussian",
                rbf_gamma=None,
            ),
            esp=dict(
                **d["esp"],
                use_phi=True,
                use_E=True,
                inject_E_into_v=True,
                add_E_norm_to_s=True,
            ),
            fitting_net=dict(
                **d["fitting_net"],
                extra_invariants=dict(
                    use_v_norm=True, use_v_sum_norm=False, use_v2=False
                ),
                extra_esp_features=dict(
                    add_phi_feat=False, add_E_norm=False, add_vsum_dot_Ehat=False
                ),
            ),
        )
    return m


def reference(m):
    name = m["architecture"]
    return "mlp_qmmm.architectures." + name.replace("-", "_"), FAMILIES[
        name.rsplit("-", 1)[0]
    ]


def bound_config(m):
    m = deepcopy(m)
    module, cls = reference(m)
    m.update(module=module, inputs=INPUTS)
    m["class"] = cls
    m["n_types"] = len(m["species"])
    for k in ("descriptor", "esp", "fitting_net"):
        if k in m:
            m[k]["n_types"] = len(m["species"])
    return m


def build(m):
    module, cls = reference(m)
    ctor = getattr(import_module(module), cls)
    if cls == "AngularModel":
        return ctor(m["descriptor"], m)
    return ctor(dict(model=bound_config(m)))
