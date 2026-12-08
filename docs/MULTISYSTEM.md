# Multisystem training (v0.3)

The new data path is shared by the four models. Existing YAMLs without any of
`datasets`, `energy_normalization`, `outlier_detection`, `split`, `sampling`, or
`storage` retain the legacy reader and normalization. Named sources currently
use the NumPy adapter. CHARMM-only legacy training remains supported unchanged.
No neural-network forward signature is changed.

## Quick start

Copy `examples/trainer_multisystem.yaml`, set the source paths and verify the
raw units/signs, then run `mlp-qmmm config.yaml --strict-schema --check-config`
and `mlp-qmmm config.yaml`. Use `egnn_flex` or `dpmm_flex` for differing QM
species order or size; static models still require one QM species ordering.
The full example uses direct high-level labels, one reference Hamiltonian,
and atomic-reference offsets. To learn delta labels use `energy_mode: diff`;
all sources must supply compatible high and low labels. Neither reading nor
normalization should mix unrelated electronic methods merely because the
units agree. Use per-source `adapter_kwargs` to override the common units
and sign convention, not to combine incompatible energy definitions.

```yaml
datasets:
  - name: CM
    input: './data/CM/*.npz'
    formal_charge: -2  # optional, verify from calculation
    multiplicity: 1   # optional, verify from calculation
    window_regex: 'frame_(\d+)_'
  - name: DHFR
    input: './data/DHFR/*.npz'
    adapter_kwargs:
      energy_unit: ev
      gradient_unit: ev/angstrom
      coordinate_unit: angstrom
      input_gradient_type: gradient
```

Each dataset entry is one system; all its trajectories, umbrella windows and
reaction states should share its name. Use a list of paths for multiple runs
of a system. Dataset names are unique. `trajectory_regex`, `window_regex`
and `frame_regex` operate on the source path with exactly one capture group;
constant `trajectory_id`, `window_id` and `frame_id` are also supported.
Missing optional metadata are represented by empty strings. `formal_charge`
and `multiplicity` are metadata, not neural-network inputs. The original
NPZ files are read-only. `datasets` takes precedence over the ordinary `input`
field, if both are supplied.

## Energy normalization

Choose raw energy source `high`, `low` or `diff` in `adapter_kwargs.energy_mode`.
Legacy `_demean`, `_zscore`, `_divmean` mode names remain accepted; with an
explicit `energy_normalization` section, that section determines the reference
and scale. Named datasets default to `atomic_reference` and `scale: none`.
If enabling the new data path for a single ordinary input without an explicit
normalization, its historical mode determines the default reference and scale.

For each frame, use a reference `r(frame)` that is independent of coordinates
and a single positive common scale `s`:

```
y = (raw_energy_eV - r(frame)) / s
E_phys = s * model_energy + r(frame)
g_phys = s * model_gradient
```

The raw energy arithmetic and fit use float64. The training residual is
float32; derivative targets remain physical eV/angstrom (or eV/(e angstrom)
for ESP derivatives). Reference parameters never use held-out energy labels.

| Method | Reference |
|---|---|
| `none` | zero |
| `global_mean` | one train mean |
| `system_mean` | train mean for the named system |
| `composition_mean` | train mean for elemental count vector plus optional formal charge and multiplicity |
| `atomic_reference` | least-squares fitted elemental energies |
| `atomic_reference_zscore` | atomic reference and residual standard-deviation scaling |
| `atomic_system` | atomic reference plus fitted per-system residual mean |

`scale: none` (1 eV numerical scale), `std` (global training residual SD),
and `mean_abs` (absolute raw training mean, for legacy divide-by-mean semantics)
are available. The scale is common to all systems so the existing derivative
losses remain correct. `atomic_reference_zscore` always selects `std`.

Atomic references are fitted by SVD on the training elemental-count matrix,
including explicit link atoms as QM atoms. Rank-deficient fits use the
minimum-norm solution. An unseen composition outside the fitted row space
is rejected: coefficients cannot be identified there. Even a composition
within that span is not guaranteed to be chemically transferable. The
model itself must generalize. System/composition means require the matching
fitted key. Arbitrary system-specific shifts can obstruct a shared potential
if the same physical input occurs with different system labels; use atomic
references when comparing absolute energies or transferring to new systems.
Do not independently demean umbrella windows, reactant/product states or
replicas of the same reaction.

The full reference definition is saved in `energy_normalization.json`,
`model_io.json` and checkpoints. `reference_eV` is the common scalar component,
not the total per-frame reference for grouped/atomic methods. The evaluator
restores the complete per-frame reference. For an external MD interface:

```python
from mlp_qmmm.core.normalization import reference_for
import json
norm = json.load(open('runs/multisystem/energy_normalization.json'))
# frame contains qm_Z and, for grouped references, matching metadata.
ref = reference_for(frame, norm)
energy_eV = norm['scale_eV'] * model_energy + ref
force_eV_A = -norm['scale_eV'] * model_gradient
```

The exported neural module predicts residual energy, not the restored absolute
energy. GENESIS/CHARMM deployment bridges were not modified. The legacy bridge
metadata export rejects nontrivial new reference schemes. Link-force
redistribution remains the MD engine's responsibility.

## Splitting and filtering

`split.strategy` options: `random`, `stratified_system`, `grouped_trajectory`,
`grouped_window`, and `leave_one_system_out` (set `test_systems: [name]`).
The trainer's validation/test fractions apply per system for stratified and
within-system group splitting; group sizes make realized fractions approximate.
Leave-one-system-out reserves the specified systems as test data and randomly
splits the remaining frames into train/validation; it ignores the nominal test
fraction. Grouped split requires at least two (or three with test) groups per
system. System-specific normalization cannot evaluate a held-out system with
no fitted reference. Use `atomic_reference` if its training row space supports
the held-out composition, or a physically chosen common reference.

```yaml
outlier_detection:
  enabled: true
  group_by: system_id  # composition, global, atomic_residual
  energy: true
  energy_fence_k: 3.5
  min_group_frames: 8
  apply_to: train
  gradient:
    enabled: true
    metric: max_l2  # mean_l2 or median_l2 also available
    fence_k: 3.5
    # keys: [qm_grad_high, mm_espgrad_high]  # otherwise configured derivative losses
```

The new path disables adapter filtering. Explicitly set old `energy_outlier`,
`de_outlier`, and `grad_outlier` flags to false. Statistical filters operate on
the selected energy target and physical gradients, after splitting. Bounds
are fit only on the unfiltered training subset; then the final normalization
is fitted on retained training data. Default `apply_to: train` leaves validation
and test untouched. `all` applies the same train-fitted bounds to held-out
frames; this changes the evaluation population and is reported. Groups with
insufficient training data or a degenerate IQR are not blindly excluded.
Atomic-residual filtering uses a provisional atomic fit from training only.
Do not treat physical high-energy reaction states as automatically invalid.
`filter_report.json` contains thresholds and excluded indices/sources.
`dataset_manifest.json` records canonical pre-filter order, raw energies,
composition, system and split assignment, including exclusions.

## Sampling and size budgets

`sampling.strategy` accepts `uniform_frames` (default), `uniform_systems`,
`sqrt_proportional`, `weighted` (dataset entry `weight`). `epoch_size` optionally
changes total draws; otherwise use the retained training count. Integer quotas
are derived by largest remainder. Balanced sampling redraws from every system
per epoch, cycling through randomized pools without replacement until a pool
is exhausted. Repeated draws are possible for oversampled systems. The budget
sampler reserves worst-case per-system candidate-pair costs for balanced slots;
this safely fixes the number of batches for OneCycle and resume at the expense
of conservative packing. Ordinary uniform frame sampling uses exact frame
candidate costs. This changes the training sampling distribution, not the
validation/test population. `sampling_summary.json` records quotas and policy.
Use existing `qm_equal_frame_weight` and `mm_equal_frame_weight` trainer
options to avoid larger systems dominating atom-count-weighted losses.
The trainer still averages losses within batches; quotas are not a promise of
exact equality of optimizer-gradient contributions.

## Storage

- `memory`: canonical arrays in RAM, tensor samples cached lazily.
- `indexed`: bounded-size raw reader chunks, one canonical numeric NPZ per
  frame on temporary local disk, loaded on demand.
- `sharded`: bounded-size reader chunks, SQLite shards containing uncompressed
  numeric NPZ records, read on demand. No additional storage dependencies.

`chunk_frames` controls peak parsing memory, `shard_frames` controls file
count per shard, and `cache_dir` selects the parent of a temporary cache.
Prefer a node-local scratch filesystem for indexed/sharded runs. Staging is
rebuilt at each run/resume, not a permanent database. Use enough disk space
for the canonical arrays and held-out export. Disk-backed training streams
held-out test archive export through memory-mapped NPY members; the evaluator
itself currently loads its test dataset into memory. Set `max_frames` or
separate evaluation runs for very large evaluations. GPU throughput and
filesystem performance have not been benchmarked; disk I/O can be slower than
RAM. Both disk backends avoid loading all coordinate/derivative arrays into
RAM, but scalar metadata, composition and index tables are still resident.

## Evaluation and restart

Saved test archives include system metadata and per-frame energy references.
External evaluation accepts `dataset.system_id` (single known source) or
`dataset.datasets` (multiple named sources). Specify raw unit conventions for
external files, including per-source overrides if necessary. The evaluator
writes `per_system_metrics.csv` in addition to aggregate and per-frame metrics.
No fitting is performed using evaluation energy labels. See
`examples/testing_multisystem.yaml`.

`resume_from` restores the full checkpoint, including sampler RNG, energy
reference and scale. The data fingerprint includes grouping metadata; changed
sources or training settings are rejected. `pretrained_from` preserves the
original normalization and species mapping. A previously unknown grouped
reference or unsupported atomic composition is rejected. Legacy checkpoints
continue to work on the legacy data path; cross-path weight migration is not
implemented. As before, resume into a fresh output directory.

## Checks

`PYTHONPATH=src python tests/test_multisystem.py` runs synthetic CPU regression
checks; `python tools/check.py --browser` runs the complete suite. No production
QM/MM training or GPU performance tests are included. QM charge/spin
conditioning and an on-disk evaluator are separate future work.
