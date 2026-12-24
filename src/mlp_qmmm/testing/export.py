from typing import Dict
import torch
from torch import Tensor, nn
from ..artifacts.io import save


class Deploy(nn.Module):
    __constants__ = ["angular"]

    def __init__(self, net, species, z, ids, state, shift, angular):
        super().__init__()
        self.model = net
        self.physical_md_export = True
        self.angular = angular
        self.scale_eV = 1.0
        self.shift = float(shift)
        self.register_buffer("fixed_species", torch.tensor(species, dtype=torch.long))
        self.register_buffer("fixed_z", torch.tensor(z, dtype=torch.long))
        self.register_buffer("fixed_ids", torch.tensor(ids, dtype=torch.long))
        self.register_buffer(
            "fixed_state", torch.tensor([state[0], state[1] - 1], dtype=torch.float32)
        )

    def forward(
        self,
        qm_coords: Tensor,
        atom_types: Tensor,
        mm_coords: Tensor,
        mm_Q: Tensor,
        mm_type: Tensor,
    ) -> Dict[str, Tensor]:
        if (
            qm_coords.size(1) != self.fixed_z.numel()
            or atom_types.size(-1) != self.fixed_z.numel()
            or bool((atom_types < 0).any())
            or not bool((self.fixed_species[atom_types.long()] == self.fixed_z).all())
        ):
            raise ValueError("Export topology mismatch")
        if self.angular:
            out = self.model(
                qm_coords,
                atom_types,
                mm_coords,
                mm_Q,
                mm_type,
                self.fixed_state.expand(qm_coords.size(0), 2),
                False,
            )
        else:
            out = self.model(qm_coords, atom_types, mm_coords, mm_Q, mm_type)
        out["energy"] = out["energy"].double() + self.shift
        return out


def export(net, table, c, shift, system, dest):
    if "energy" not in c["losses"]:
        raise ValueError("Missing absolute energy training target")
    if c["processing"]["energy_mode"] == "delta":
        raise ValueError("No absolute MD export of delta model")
    rows = [
        i
        for i in table.indices("all")
        if not system or table.meta[i]["system"] == system
    ]
    if (
        not rows
        or len(
            {
                (
                    table.meta[i]["system"],
                    table.meta[i]["topology"],
                    tuple(table.meta[i]["state"]),
                )
                for i in rows
            }
        )
        != 1
    ):
        raise ValueError("Choose one fixed topology and state via --system")
    i = rows[0]
    r = table.meta[i]
    f = table[i]
    m = c["model"]
    z = f["qm_Z"].tolist()
    ids = f.get("qm_idx")
    if (
        ids is None
        or ids.dtype.kind not in "iu"
        or len(ids) != len(z)
        or min(ids) < 1
        or sorted(set(ids.tolist())) != ids.tolist()
    ):
        raise ValueError("Need ordered, positive unique qm_idx for export")
    ids = ids.tolist()
    species = m["species"]
    wrapper = Deploy(
        net.cpu(), species, z, ids, r["state"], shift, "-v5-" in m["architecture"]
    ).eval()
    if not hasattr(torch.jit, "script"):
        raise RuntimeError(
            "Install a TorchScript-capable PyTorch release, tested with 2.8 CPU"
        )
    script = torch.jit.script(wrapper)

    def arg(key):
        return torch.tensor(f[key], dtype=torch.float32)[None]

    args = [
        arg("qm_coords"),
        torch.tensor([[species.index(k) for k in z]]),
        arg("mm_coords"),
        arg("mm_Q"),
        arg("mm_type"),
    ]
    expected = wrapper(*args)
    dest.mkdir(parents=True, exist_ok=False)
    script.save(str(dest / "model_md.pt"))
    check = torch.jit.load(str(dest / "model_md.pt")).eval()(*args)
    for k, v in expected.items():
        torch.testing.assert_close(v, check[k])
    save(
        dest / "model_md_io.json",
        dict(
            model="model_md.pt",
            qm_idx=ids,
            qm_Z=z,
            species_z_ordered=species,
            system=r["system"],
            layout="dense",
            surface="high",
            reference_added_eV=shift,
            energy_unit="eV",
            gradient_unit="eV/angstrom",
            gradient_type="gradient",
            formal_charge=r["state"][0],
            multiplicity=r["state"][1],
            abi="genesis-five-input-direct",
            implementation=m["architecture"],
            **{
                k: f[k].tolist()
                for k in ("qm_is_link", "qm_link_parent_qm", "qm_link_parent_mm")
                if k in f
            },
        ),
    )
