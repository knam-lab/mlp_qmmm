# MLP-QMMM trainer layer

## Installation

Install from the package root with `python -m pip install -e .`. See [v0.4 options](TRAINERS_V04.md) for spatial weighting. The commands below use the legacy examples.

```bash
python -m mlp_qmmm.b_training examples/trainer_static.yaml --check-config
python -m mlp_qmmm.b_training examples/trainer_static.yaml
python -m mlp_qmmm.b_training_flex examples/trainer_flex.yaml --check-config
python -m mlp_qmmm.b_training_flex examples/trainer_flex.yaml
```

`--check-config` checks configuration-level rules and prints the resolved trainer config. It does not load frames or instantiate the model. Adapter and model-specific checks run during training. The examples are new-training presets, not accuracy-validated hyperparameters. Edit input paths, species, device, targets, and output directory before running. To use DP-MM, replace the example model block with `architecture: dpmm` or `architecture: dpmm-flex` (the model's own defaults then apply).

## Model selection

| `model.architecture` | Trainer | Class |
|---|---|---|
| dpmm | static | DeepPotMM |
| eie-egnn | static | EIEGNNEquivariant |
| dpmm-flex | flexible | DeepPotMMFlex |
| eie-egnn-flex | flexible | EIEGNNEquivariantFlex |
| eie-egnn-v04 | static | EIEGNNEquivariant with split energy |
| eie-egnn-v04-flex | flexible | EIEGNNEquivariantFlex with split energy |

The old `model.module`, `model.class`, `model.inputs` form still works. A shortcut supplies those values when omitted. The built-in forward signatures are checked. To add a new architecture, use an explicit import path or add an entry to `MODELS` if it follows a compatible forward contract.

`trainer.species` optionally supplies an ordered vocabulary of atomic numbers. Otherwise the full dataset determines a sorted vocabulary. Explicit `n_types` values must agree and cover the vocabulary; if omitted, the v0.4 split EIE-EGNN uses the vocabulary length and the other models default to max(6, vocabulary length), preserving the old six-channel default. Unobserved configured species receive no direct supervision. Reuse the same species order when loading existing checkpoints.

## Data and batching

Static training requires the same QM species sequence in all frames and no QM padding. MM arrays are stacked, padding to the batch maximum if needed. Flexible training strips trailing padding according to N_qm/N_mm while retaining masked physical MM sites; it concatenates each region and constructs qm_batch/mm_batch/num_graphs. NumPy flexible defaults are `flex: true`, `max_qm: null`, `max_mm: null`. CHARMM's parser still returns padded MM arrays, which are trimmed by the flexible trainer.

The flexible trainer optionally supports `max_qm_atoms_per_batch`, `max_qq_pairs_per_batch`, `max_qmmm_pairs_per_batch`. Candidate pair budgets are sums of Nq(Nq-1) and Nq*Nm, not actual cutoff-selected edge counts. Each individual frame must fit. `batch_size` is the maximum number of frames. When budgets are enabled, membership is greedily formed once; training batch order and within-batch order are shuffled each epoch. This keeps OneCycle's step count fixed. These limits are proxies, not guarantees of GPU memory usage.

Splits are random, reproducible for the specified seed, and saved as indices in adapter-kept frame order. Validation must be nonempty; test_fraction can be zero. There is not yet a system/trajectory-grouped split or a mechanism for holding out reaction windows. The adapter still filters before splitting; use `energy_outlier: false` (and other outlier switches off) when a leakage-free evaluation or heterogeneous absolute energy dataset requires it. Energy normalization is refitted on the training split by default; `energy_stats_scope: all` preserves the old all-data convention.

## Labels, normalization and metric definitions

A single model predicts one scalar energy surface. Generic `qm_grad` / `mm_grad` / `mm_espgrad` losses resolve according to the selected energy mode. Explicit high/low/delta gradient labels must agree with that mode. Missing supervised targets are errors, not zero-filled. For a difference model, use `energy` or `dE`, `qm_dgrad`, `mm_dgrad`, `mm_espgrad_d`. The supplied parsers do not supply reference `mm_esp` by default. A requested charge-derivative loss needs actual labels.

Model energy is y=(E-reference)/scale. Autograd outputs are dy/dR, dy/dq; trainer multiplies the derivative heads by scale before comparing against physical labels. Reported energy RMSE is also multiplied by scale; energy criterion itself is still evaluated in normalized space. `energy_normalization.json` and `model_io.json` retain both reference and scale. **Exported models are unchanged, not wrapped to restore physical units.** Downstream code must restore E=scale*y+reference and multiply gradients/ESP by scale. Raw normalized outputs cannot be used directly in MD for scaled modes. No atomic reference-energy scheme or QM net-charge/spin conditioning is introduced.

Masked MSE/RMSE counts valid Cartesian components. `mm_equal_frame_weight: true` computes a mean per valid frame then aggregates frames, excluding frames with no valid MM observations. QM frame-equal weighting is independently available. Metrics accumulate numerators and denominators over the entire split; RMSE is the square root of the pooled MSE. Energy RMSE has units eV (or kcal/mol); Cartesian gradient eV/Å (or kcal/mol/Å); charge derivative eV/e; ESP-gradient eV/(e Å). CSV RMSE always uses physical eV-based units. The `loss_*` columns are the criterion values (normalized for energy if selected), not RMSE; `total_loss` is the mean of batch objectives and `total_loss_unw` is the mean of pooled per-key criteria. `weight_*` records average base × LR-scheduled weight, excluding uncertainty weight; `sigma_*` is the epoch-end learned uncertainty value. Zero base-weight losses can be used for reporting and still participate in the unweighted monitor. MM sites at |q| <= 1e-12 are excluded from ESP-gradient loss, matching adapter safe division.

## Training, checkpointing and progress

Adam, MSE/MAE/SmoothL1, uncertainty weighting, LR-dependent loss groups, plateau/exponential/mixed/OneCycle/none schedulers, clipping, rotation/centering, rotated evaluation and goal-based stopping are supported. LR weight ratios are clipped to [0,1] to avoid unintended weight overshoot under OneCycle. `monitor` defaults to val_unw; `rmse:<loss key>` selects a physical eV-based RMSE. Best checkpoint saves the absolute minimum; early-stop min_delta controls patience rather than checkpoint selection. `early_stop_patience: 0` disables patience stopping. Goals must all be met for the requested number of consecutive checks.

Progress is a live batch bar on a terminal, with plain epoch tables and file logs in noninteractive HPC jobs. `print_every`, `progress_every`, `live_progress`, `print_keys`, `print_detail`, `print_units`, `save_progress`, and `progress_txt` control output. A progress log has no ANSI escape codes. CPU tensors are loaded and collated once per batch, then transferred; gradient metric accumulators stay on-device until epoch end. Rotation augmentation defaults to true for old configs; the efficient example disables it because the built-in models are invariant/equivariant (still useful as a diagnostic).

See [restart and transfer](RESTART.md) for checkpoint state, training modes and adapter options.
