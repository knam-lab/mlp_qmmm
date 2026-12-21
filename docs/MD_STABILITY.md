# v0.4 — MD-oriented EIE-EGNN

This release builds on the later v0.3 optional-ESP archive. Legacy EIE-EGNN behaviour and DPMM are retained unless explicitly enabled. Both dense and packed models share `md_physics.py`; the dense model retains its original five-tensor input and output dictionary. The new architecture requires retraining. This is a stability-oriented release candidate, not a guarantee of stable trajectories.

## Starting with a small reaction-coordinate dataset

1. First replay one known frame in Python and the MD bridge. Compare input order including link H, active MM masks, charges, coordinates and raw gradient components before conversion. Use `model_md.pt` for the static EIE-EGNN when the caller expects eV and Å. Convert gradients to forces exactly once. Check whether the bridge multiplies charge-normalized MM gradients by charge. Check that a delta model has its reference energy and forces added exactly once. If both architectures fail on the first few steps, resolve any discrepancy here before fitting another model.
2. Train a new model using the recommended preset. Hold out contiguous windows or independent trajectories. Compare maximum per-atom errors and high percentiles on the held-out frames in addition to mean errors. For a fair comparison, use the same split and labels with and without the new settings.
3. Save frames before the first extreme displacement, identify the affected pair or fragment, and obtain reference energies and gradients for nearby distortions. Include off-coordinate motion in the next training round. An isolated MM atom or whole fragment drifting away will not be fixed by an internal QM bond wall.
4. Check short trajectories as described below. Stop on nonfinite values, sudden temperature changes or unexpected geometry. A timestep reduction by itself does not repair an incorrect potential.

### New EIE-EGNN option for smoother local interactions

Both EIE-EGNN trainers support `model.md_stability.quintic_cutoff: true` with MD conditioning enabled. The recommended settings now use this for QM messages and local MM radial features. The envelope is (1−t)³(1+3t+6t²), where t is distance divided by the cutoff and clamped to [0,1]. Its first and second derivatives vanish at the cutoff. Global electrostatics remain separate. Older configurations default to the cosine envelope. Retrain when changing the envelope. No extra trainer is needed.

### Optional stretch energy for static EIE-EGNN

Leave `model.md_stability.stretch_pairs` blank unless a specific nonreactive bond has been identified. This option changes the Hamiltonian and can bias free energies. Only use it with fixed, consistently ordered, unwrapped QM coordinates, full unscaled targets and repulsion enabled. Do not restrain reaction coordinates, labile bonds, metal coordination or link atoms. A raw index does not follow a permutation. Reindex pairs if atom order changes.

The syntax is a quoted string of records separated by semicolons. Each record contains two one-based QM row numbers, onset in Å and stiffness in eV/Å². For example, `stretch_pairs: "1 2 1.5 8"` is a syntax illustration only. Set onset beyond the validated physical range across all states. For excess x = max(0, distance − onset), the added energy is 0.5 k x³/(x + 0.1 Å). The energy and first two derivatives vanish at onset. The term acts during training and scripted inference. It preserves net force and torque. Record its activation during MD and check sensitivity against an unrestrained reference before reporting thermodynamics. The exported metadata records the settings.

### Studio presets

Use the six architecture-specific examples and adjust the batch size to the number of active MM sites and available device memory.

## Quick start

```bash
python -m pip install -e .
cp examples/trainer_eie-egnn.yaml config_md.yaml
mlp-qmmm config_md.yaml --strict-schema --check-config
mlp-qmmm config_md.yaml
```

The sample selects static `eie-egnn`, full `high_demean` energy, automatic QM species inference, explicit eV/Å gradient labels, and a small batch suitable for large MM padding. These are *example choices*: retain the actual dataset path, label level, units, species, and reasonable batch size from your existing configuration. A direct MLP/QM/MM run needs full high- or low-level targets, not `diff_demean`. For a delta model disable repulsion, pair readout and guards and include the reference Hamiltonian during MD. Never silently switch the target surface. If input labels are physical forces, set `input_gradient_type: force` with the correct units (the adapter converts to positive derivatives). Do not assume qminfo labels have the right sign. Keep outlier filtering disabled while acquiring reference data for distorted structures. A validation set should hold out trajectories/windows, not just highly correlated random frames; use the multisystem grouping facilities when appropriate.

## Changes

- **Repulsive prior:** screened ZBL nuclear repulsion for full energies only. A C2 quintic switch is defined by fractions of the pair's summed covalent radii (default 0.55–0.75). This is an additive term inside the energy differentiated by autograd, so no label subtraction or force clipping is required; the fitting network learns the residual against the original labels. It vanishes outside the chosen short range. Radii are heuristics and must be verified on real strained, bonded, link-H and transition-state configurations; unsupported species fail explicitly. Exact QM overlaps fail rather than return a fabricated zero force. It is not a bonding potential or a correction for QM–MM double counting.
- **Electrostatic regularization:** a compact fourth-order polynomial in squared distance joins the bare Coulomb kernel at 0.8 Å (default). Potential, field, and optional field-gradient tensor use the same kernel; outside the radius they retain bare point-charge electrostatics. This changes only the neural descriptors, not the reference Hamiltonian or GENESIS electrostatic treatment. Vary or disable (`electrostatic_radius: 0`) if inconsistent with your reference data. Smooth local directional features and scale the global potential/field before injection.
- **Feature conditioning:** optional smooth, rotation-equivariant vector magnitude map and smooth weighted-degree scaling of scalar/vector messages; bounded latent vectors do not imply bounded physical forces. No clipping of output forces. Smooth messages and `kmax=0` are required for this preset. Use `tanh` or `silu`, not ReLU. AMP is disallowed for this preset while second-derivative accuracy is being validated.
- **Input/output checks:** active coordinate/charge finite checks and finite energy/Cartesian-gradient checks. Padding remains masked. Direct `mm_grad` is the physical Cartesian derivative, `mm_espgrad_d` is charge-normalized and maintained for the original GENESIS bridge. Do not treat either as a negative force.
- **Physical deployment export:** static EIE-EGNN runs with TorchScript export enabled generate both `model_script.pt` (original normalized training/evaluation artifact) and `model_md.pt` (physical eV, eV/Å, eV/e and eV/(e Å); constant energy reference omitted). The latter is the deployment artifact; the evaluator rejects it to avoid double scaling. `model_md_io.json` records species and units. For demean-only targets the scale is 1. The repulsive prior currently requires unscaled full energy (raw or demeaned, including unscaled multisystem references). This restriction prevents adding physical eV to normalized output. Packed training retains the eight-input eager API; use dense training for current GENESIS.

The former model is not automatically changed. With `model.md_stability.enabled: false` (or omitted), the previous settings and checkpoint parameter keys are retained. Enabling new features changes the energy surface: start a fresh run and do not use a resume checkpoint. Do not attach ZBL to existing exported weights and deploy them as a scientific result.

## Starting settings for the new model

```yaml
model:
  architecture: eie-egnn
  descriptor:
    smooth_message_cutoff: true
    kmax: 0
    act: tanh
  md_stability:
    enabled: true
    repulsion: true
    repulsion_on: 0.55
    repulsion_off: 0.75
    repulsion_scale: 1.0
    electrostatic_radius: 0.8
    direction_eps: 0.05
    phi_scale: 10.0
    electric_scale: 5.0
    field_cap: 5.0
    vector_cap: 5.0
    normalize_messages: true
trainer:
  amp: 'off'
  export_script: true
```

Merge into your existing configuration; the complete example also sets initial loss weights and optimizer values. Tune on force distributions and energy errors, not on these defaults alone. No exact total-charge constraint or long-range QM-QM dissociation correction is imposed: the correct QM charge, spin, and reference long-range Hamiltonian are system-dependent. The current fixed-composition EIE-EGNN does not guarantee physically correct dissociation asymptotes. Train on reference geometries spanning the relevant stretching, compression, coordination and boundary configurations.

## Validation before MD

```bash
python tools/md_validate.py runs/eie-egnn/model_md.pt /path/to/frame.npz \
  --species 1 6 8 12 15 --max-mm 60000 --pair 1 2 --output scan.json
```

The tool reads standard single-frame NPZ coordinates, `qm_Z`, `mm_Q` and optional `mm_type`/counts. The model operates in eV and Å. Use `--coordinate-unit bohr` if the source coordinates are Bohr; `--scale` is for older normalized scripts only. Select real chemically meaningful P–O, Mg–O, O–H and boundary pairs (one-based array indices, not atomic IDs). It reports finite differences, maximum force magnitudes, net gradient, charge weighting and pair scans. The fixed-coordinate scan can generate overlaps with other atoms and is intentionally out of distribution: it is not a reference chemical energy curve. Compare against QM/MM reference forces and real system geometries; compare the exact same input with the GENESIS diagnostic patch before production. Use 0.5 fs and 0.25 fs short NVE tests and verify energy conservation; compare at equal physical time. Never run a large umbrella array before validating one window.

Tests: `python tools/check.py` includes legacy suites and new `tests/test_md_stability.py`. The new test verifies compact-kernel derivatives, repulsive prior, dense/packed parity including parameter derivatives, symmetry, finite differences, padded MM masking, finite active QM–MM overlap, and scripted physical-unit export. Actual GENESIS/LibTorch 2.15, GPU, and production trajectories require external validation.
