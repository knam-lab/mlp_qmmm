# Efficient EIE-GNN (static and flexible)

Copy `painn_mm.py` and `painn_mm_flex.py` into `src/mlp_qmmm/b_nn_types/`. The class names and model forward contracts are unchanged from the preceding versions. The modules do not import from one another. `egnn_efficient.yaml` is a model configuration fragment, not a complete trainer config. The tests use synthetic data and CPU PyTorch.

## Model choices

With no new config keys, legacy physical pathways and network widths are preserved, and `descriptor.factorized_messages` is true. The first affine layer is split into node-wise projections and edge-wise projections, with the existing state-dict keys and weights. Vector-channel sums are reused; the static model also contracts neighbor messages without constructing the full vector-message tensor. Different summation orders can change floating-point roundoff. Set `factorized_messages: false` to evaluate the unsplit first affine layer.

New options (all under `model`):

- `descriptor.shared_message_mlp: false`: when true, one invariant MLP produces scalar messages and both sets of vector coefficients. This changes the model and parameter shapes. Retrain.
- `descriptor.smooth_message_cutoff: false`: when true, multiply complete scalar and vector messages by the cosine cutoff (the existing RBF cutoff remains). This changes the learned energy function even with identical weights. Retrain or fine-tune. Hard `kmax` switches remain discontinuous; keep `kmax: 0` for smooth QM-QM cutoff behavior.
- `local_mm.enabled: false`: independent local charge moments aggregated before atom-wise projections; defaults `rc: 4.5`, `n_rbf: 16`, `radial_basis: gaussian`, `rbf_gamma: null`, `charge_channels: signed`, `hidden: [64]`, `use_scalar: true`, `use_vector: true`, `mode: radial`. `split` uses positive and negative charge magnitudes in separate radial channels (nondifferentiable at zero charge). Scalar MLP is centered at zero, vector linear projection is bias-free. Both additions vanish for an empty MM environment. The direction convention is QM minus MM, matching the original field. Only local radial mode is implemented.
- `field_gradient.enabled: false`: analytic point-charge electric-field gradient over all active supplied MM sites, independent of the original ESP/E switches. Add scalar invariants `||T||_F`, `E^T T E` and optionally the vector `T E`. Defaults `hidden: [32]`, `use_vector: true`, `scale: 1.0`, `electric_scale: 1.0`, `min_distance: 0.0001` Å. Tensor and field values are divided by their respective configurable scales. The minimum-distance guard is numerical only, not a physical short-range model. Avoid overlapping real sites. This option adds work and may need feature scaling. The existing global ESP/field computation is not fused with this optional calculation.

Global ESP/E and all fitting features remain unchanged. Local and field-gradient features are injected once, before the QM-QM layers. These additional features do not replace the existing electrostatics; they are inputs to the same learned energy, not separate energy terms. Enabling them adds new parameters, so strict loading of legacy weights will fail; use a deliberate transfer-learning strategy or train from scratch. Static/flexible state dicts are strictly interchangeable with identical configuration and global species mapping.

## Forward contracts

Static: `(qm_coords, atom_types, mm_coords, mm_Q, mm_type)` with homogeneous QM layouts and dense `(B,N,...)` arrays.

Flexible: `(qm_coords, atom_types, mm_coords, mm_Q, mm_type, qm_batch, mm_batch, num_graphs)` with packed arrays, graph IDs and no QM padding. All QM atoms must be real. MM activity is `mm_type > 0`; empty MM groups are valid. Species are contiguous zero-based indices, not atomic numbers. Both return the existing aliases, with `(B,1)` energies and gradients in original input order. Coordinate outputs are **gradients**, not negative forces. Forward requires enabled autograd (including eval); training creates higher-order graphs for derivative losses. Energy target scaling remains a trainer responsibility.

## Verification and limitations

Run `python test_egnn_equivalence.py` next to the modules. The optional `--baseline` argument takes a directory containing the preceding static `painn_mm.py` for regression checks. The supplied code has been checked on CPU with PyTorch 2.10.0: strict static/flexible loading, prior static predictions, FP32/FP64 derivatives, parameter gradients, optional paths, empty environments, heterogeneous batches, reflection/translation/permutation tests, finite differences and static TorchScript. No production accuracy or GPU speed has been established. The efficient preset is a candidate for ablation. Flexible compilation and GPU-specific profiling remain outstanding. No trainer, parser, architecture initializer or deployment file is modified. Connectivity caching, Verlet neighbor lists, explicit local edge MLPs, fused kernels and batch interaction budgets are deferred. Local graph selection and flexible QM-QM selection still build per-system dense distance blocks. Global MM selection itself must be smooth if energy continuity is required in MD.
