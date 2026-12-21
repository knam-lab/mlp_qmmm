# EIE-EGNN v0.4 • direct energy training

Select eie-egnn-v04 for fixed-order training or eie-egnn-v04-flex for packed training with variable compositions. Original eie-egnn, eie-egnn-flex, dpmm and dpmm-flex names remain available. Start a fresh fit. Older weights cannot initialize the new branches directly.

## Getting started

From the unpacked source directory, use Python 3.10+ and the PyTorch build for your device. Edit examples/trainer_eie-egnn-v04.yaml to point to your data. The supplied YAML targets GPUs, full high-level energy with the training mean removed, Å, eV and energy gradients in eV/Å. Change input_gradient_type to force only for force labels. See NUMPY_UNITS.md for other conventions. Use one frame per NPZ. Keep scan files and holdout sets outside the training glob.

```bash
python -m pip install -e .
trainer-staticv4 examples/trainer_eie-egnn-v04.yaml --strict-schema --check-config
trainer-staticv4 examples/trainer_eie-egnn-v04.yaml
```

The static physical export uses eV and Å. It omits a coordinate-independent energy reference. Check gradients against signed finite differences before deployment. Packed models use checkpoints by default.

The offline web/standalone.html opens on the new static model. Select a layout and apply recommended settings after choosing the target. The browser preserves data-specific settings, including padding and species. NumPy presets defer MM padding to batching. Set the deployment capacity independently. See [trainer settings](TRAINERS_V04.md).

## Chemistry and model

Leave trainer.species null and omit model.n_types for automatic sorted inference from QM atomic numbers. H, C, N, O, Mg, P, S map to 1, 6, 7, 8, 12, 15, 16. Seven distinct species give 28 unordered pair functions with 24 coefficients each. For explicit order use trainer.species in the order the bridge must use. Never reuse a channel map from a different fit. Cover each deployed QM species in the training split and validate relevant bonding environments. Static batches require consistent atom order. For heterogeneous data see MULTISYSTEM.md for grouped splits and per-composition references. MM sites use charge and coordinates. A QM N embedding needs labelled nitrogen examples.

The default screened core has radii for Z=1–36, 42, 44, 46–48, 53, 74, 78–80. Other elements require adding a reviewed radius before using the core. Each pair switches from full screened repulsion at 0.55 times the covalent radius sum to zero at 0.75 times that sum. These are short-distance heuristics. Under model.md_stability, core_switches accepts rows of Z1 Z2 full_A zero_A separated by semicolons, e.g. "7 8 0.72 1.02" for a syntax example only. Never infer a safe cutoff from one failed trajectory. Calibrate against equilibrium, compressed and reactive reference scans. The radial pair energy uses a smooth 4 Å envelope. Both core and learned pair terms require full unscaled targets in this implementation. For delta or scaled learning explicitly disable repulsion and pair_readout and remove all guards and overrides.

The 3-layer intrinsic trunk sees QM geometry and elements alone. A separate 2-layer conditioned network processes those features with the MM environment. Its output on an empty environment is subtracted using the same weights. The electrostatic kernel is regularized at short distance and vector features are bounded. Both paths participate in gradient supervision. The extra pass costs compute. No speedup is claimed.

The output keys intrinsic_energy, embedding_energy and pair_energy sum to energy. The last combines the nuclear core, learned radial correction and any active contact penalties. If an optional static stretch guard is configured, its contribution is outside these three diagnostics. The decomposition is a model diagnostic and total-energy labels do not uniquely identify physical components. A vanishing embedding correction at empty MM is enforced by construction.

## MD training options

The trainer-md command uses the existing layout engines and the YAML settings. Recommended defaults include 64 scalar and 16 vector channels, 32 radial features, learning rate 0.0003, energy/QM/MM loss weights 1/10/10, FP32, gradient clipping of parameter updates at 5 and no automatic outlier rejection. With qm_tail_fraction=0.2 and qm_top_k=4, the QM gradient objective mixes 80% ordinary loss with 20% mean of the four worst per-atom component losses in each frame. Masks are respected and smaller frames use all valid atoms. Reported RMSE retains its conventional definition. Set the fraction to zero for an ablation.

Optional static reference scans are disabled by default. Supply trainer.scan_file (one NPZ), trainer.curvature_weight and/or trainer.repulsion_weight only for full high-level labels in the same species convention. The auxiliary input always uses physical Å, eV/Å gradients and elementary charges regardless of adapter conversions. The NPZ contains:

- qm_Z [N] integer atomic numbers
- qm_coords and qm_grad [S,2,N,3] for S pairs of geometries with identical atom ordering
- mm_coords [S,M,3] and mm_Q [S,M] fixed between endpoints, no padding

Use small displacements along chosen internal coordinates, compressed first and relaxed second for repulsion. Both endpoints require independently evaluated reference gradients. One pair is sampled uniformly per training update. The curvature penalty matches the finite difference of projected forces divided by displacement length, a directional secant in eV/Å². The repulsion penalty addresses only underpredicted positive outward reference forces at endpoint zero, in eV/Å. Both errors are squared. Tune their weights on training distributions. Keep validation geometries out of the scan file. Validation and early stopping use frame losses. The trainer never invents gradient labels. Do not assume positive curvature along the reaction coordinate.

## Validation and limitations

See [validation scope](TRAINERS_V04.md). Compare held-out windows, signed reference gradients, short compression scans and multiple independent trajectories. Track both extremes of nonreactive bonds, individual transfer distances, coordination and QM–MM contacts. A random split alone cannot establish stability or transferability.