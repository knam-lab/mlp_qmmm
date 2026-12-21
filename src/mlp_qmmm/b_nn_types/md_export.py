"""Physical-unit export for the five-input E-GNN MD ABI.

The training artifact remains normalized for the evaluator. Only the deployment
artifact rescales energy and its derivatives; coordinate-independent energy
references are intentionally omitted to retain a numerically useful zero.
"""
from typing import Dict
import math
import torch
from torch import Tensor, nn


class PhysicalMDExport(nn.Module):
    def __init__(self, model: nn.Module, scale_eV: float):
        super().__init__()
        self.model = model.eval()
        self.scale_eV = float(scale_eV)
        self.physical_md_export = True
        if not math.isfinite(self.scale_eV) or self.scale_eV <= 0:
            raise ValueError('Invalid energy normalization scale')

    def forward(self, qm_coords: Tensor, atom_types: Tensor, mm_coords: Tensor,
                mm_Q: Tensor, mm_type: Tensor) -> Dict[str, Tensor]:
        pred = self.model(qm_coords, atom_types, mm_coords, mm_Q, mm_type)
        result = torch.jit.annotate(Dict[str, Tensor], {})
        for k, v in pred.items():
            result[k] = v * self.scale_eV
        return result
