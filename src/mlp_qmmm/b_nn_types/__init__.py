"""Neural network model definitions."""
from .dp_qmmm_implicit import DeepPotMM
from .eie_egnn import EIEGNNEquivariant
from .dpmm_flex import DeepPotMMFlex
from .eie_egnn_flex import EIEGNNEquivariantFlex

__all__ = ["DeepPotMM", "EIEGNNEquivariant", "DeepPotMMFlex", "EIEGNNEquivariantFlex"]

PAiNNMMEquivariant = EIEGNNEquivariant
PAiNNMMEquivariantFlex = EIEGNNEquivariantFlex
