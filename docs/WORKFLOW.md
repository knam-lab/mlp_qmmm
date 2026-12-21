# Module boundaries and training-to-testing contract

## Ownership

- `a_input_types/`: data format, units conversion, raw labels, padding and parsing. No trainer or evaluator imports.
- `b_nn_types/`: architecture and energy derivatives. Six architecture selections, no trainer, tester or GUI imports.
- `core/`: model registry and target names (`contracts`), canonical frames and collation (`data`), centering/rotation and device movement (`geometry`), masks/units/reductions (`metrics`), JSON/YAML/NPZ and weights I/O (`artifacts`, `archive`), run manifest (`manifest`), schemas (`schema`). No training or evaluation implementation imports.
- `_training/`: runtime configuration, species capacity and train-only normalization, train/validation/test splits, batch budgets, differentiable objective and metric accumulation, optimizer and scheduler, checkpointing, terminal progress, orchestration. `b_training.py` and `b_training_flex.py` select the layout only.
- `_evaluation/`: testing config, loading run/checkpoint, saved/external datasets, physical-unit restoration, inference, symmetry and timing diagnostics, scientific plots/exports. It never imports `trainer_utils` or `_training`. It does not update model weights.
- `trainer_utils.py` and `c_testing.py`: compatibility exports, not duplicated implementations. New code should import its owning module directly.
- `web_src/training/` and `web_src/testing/`: independent authored websites. `web/` is the deterministic deployable output. No website accesses the Python host or dataset. Each studio consumes its respective backend schema. `tools/build_web.py` rebuilds both; previous schema sync scripts remain compatible aliases.

Dependency direction: `training -> core <- evaluation`. Both applications may load adapters and models through the existing registry/interface. Each studio produces a separate YAML read by its own CLI.

## Run contract v1

`run_manifest.json` is written atomically with status `training` before overwriting known artifacts. It is committed with status `complete` only after training, final test, best model export and summary writing finish. The evaluator rejects an incomplete or unsupported-version manifest. This is a completion marker, not a transactional filesystem or concurrent-writer lock. Interrupted runs may need a new output directory or explicit overwrite.

The manifest declares `format`, `version`, `status`, `layout`, `best_epoch` and the `artifacts` map. Paths within the run are relative to its directory, so that a completed run can be relocated. External checkpoint paths are absolute and must remain accessible. A null artifact is explicitly unavailable; evaluation must not accidentally read an old conventional filename. A completed run with a missing selected artifact fails clearly. For older runs with no manifest, conventional paths and the original metadata are still supported.

`config_used.yml` owns architecture configuration; `model_io.json` owns ordered inputs, trained species and targets; `energy_normalization.json` owns the physical energy transform; `test_data.npz` holds numeric dense or packed labels. In the packed archive, `qm_ptr`/`mm_ptr` delimit atom blocks and `num_graphs` counts frames. Checkpoint config, species and normalization are checked against available run metadata; selecting unrelated weights without matching metadata is not valid. The manifest is an index, not a cryptographic checksum. Always retain the original training artifacts with weights. Legacy normalized models without metadata require original reference/scale, never test-set fitting.

Evaluation writes to a different directory, default `run_dir/evaluation/`. Overwrite is allowed only in a recognized previous evaluation directory and removes known generated files, not arbitrary unrelated files. Training artifacts must not be overwritten. For an interrupted evaluation without its final config marker, use a fresh output directory. No MD interface has been changed.

## Adding components

A new model should implement the dense or packed signature in `core/contracts.py` and output the established keys. Register it there, add its model-specific config schema branch and training studio selector/preset, rebuild the web artifacts, and add tests. Do not import the trainer inside architecture code. A new adapter should return canonical frames and register through `a_parser.py`. A new diagnostic should go in `_evaluation/inference.py` or an evaluation-specific module; new plots/metrics in `_evaluation/reporting.py`. Keep training-only objective and optimizer state in `_training/`. Add neutral functionality to `core/` only when needed by both consumers.
