# MLP-QMMM 0.4.2.post1 • Training and transfer guide

Install from the extracted directory with `python -m pip install dist/mlp_qmmm-0.4.2.post1-py3-none-any.whl`. Open web/standalone.html locally. All paths in YAML refer to the computer running training. The browser reads metadata locally and generates configuration files. It does not send data to a server or start training.

## Prepare data

Use a fixed model for a single consistent QM ordering. Select a flex model for variable compositions or several systems. Add one named row per system with its own directory glob and weight. See examples/trainer_multisystem.yaml. All systems must use the same input units and derivative sign convention. Check electronic structure method, charge, spin, link atoms and energy zeros. A shared species vocabulary needs training examples of each element. For correlated data hold out complete trajectories or windows where possible.

1. Verify a few frames before filtering. Compare signed coordinate derivatives with energy finite differences. Check whether the MM label is a charge-scaled gradient or a derivative per unit charge.
2. Remove failed SCF calculations using convergence flags in the source outputs when available. A finite energy alone cannot establish convergence. Review rare but valid reactive structures before discarding them.
3. Optional IQR filtering uses fences beyond the quartiles. Start at 3.5 IQR and inspect the rejected fraction per system and window. A maximum atom norm can catch a single extreme derivative that the median misses. Enable delta filtering only when both high and low data exist. Demeaning shifts the energy zero and leaves derivatives unchanged.
4. For single-source NumPy data turn on summary writing and inspect parse_summary.json. Legacy adapter filters operate before splitting. For a leakage-sensitive benchmark use independent QC rules or fit thresholds on training data with the multisystem workflow and inspect filter_report.json.
5. Choose cleanup only in the studio or set `trainer.cleanup_only: true` in a fresh config. Use a new empty output folder. Run the normal CLI. Inspect clean/manifest.json and clean/system_000/*.npz. The exporter writes one physical frame per file. Reload with eV, eV/Å, Å and **gradient**, even if the original files held forces in atomic units. Keep each system in a separate row. Start a fresh split for these new files.

## Pick the run type

Load run.json into the training studio, choose the mode and verify paths, especially after moving directories. Save to a new output directory. Preserve original input files and their order, config_input.yml, run.json, ckpt.pt, last.pt and any exported scripts. Keep test_data.npz for evaluation when enabled. It cannot reconstruct training data. Only load trusted files.

| Goal | Source | State carried over |
|---|---|---|
| Fresh | YAML and data | Fit references and make a split |
| Resume | last.pt or ckpt.pt | Epoch, weights, optimizer, schedule, scaler, RNG, stopping state, normalization and split where recorded |
| Restart weights on same data | Verified static script and adjacent run.json, or checkpoint | Weights, original split and normalization, fresh optimizer |
| Fine-tune | Best checkpoint or verified script with run.json | Compatible weights, fresh optimizer, new split for different data |

Exact split indices and a dataset fingerprint protect same-data runs. Keep seed, split fractions, filtering, source order and normalization consistent. A seed alone cannot reproduce a split after file changes. Keep an external holdout separate when new and old datasets overlap. Checkpoint resume begins at the next epoch. Reproducibility across GPU kernels, workers and library versions can vary. Keep the original epoch horizon for OneCycle and warmup cosine. For a new schedule use a weights restart. A script has no optimizer or RNG history. Packed models use checkpoints by default.

### Older v0.4 runs

For an older best checkpoint with a dataset fingerprint and split indices, leave its original scripts and config beside it and run

```bash
python tools/import_run.py runs/egnn_v04_t1/ckpt.pt runs/t1_import
```

The helper checks matching script tensors and copies verified scripts into a new folder with run.json. It references the original checkpoints. Keep them available. Standalone historical scripts without matching metadata cannot safely recover the original split.

### YAML edits

Merge these fields into the existing configuration. Keep other settings, remove stale custom save_path and progress_txt, and set a different out_dir for each run.

```yaml
trainer:
  out_dir: runs/resumed
  resume_from: runs/source/last.pt
  pretrained_from: null
  overwrite: false
  epochs: 500  # total, including completed epochs
```

For a same-data weight restart use

```yaml
trainer:
  out_dir: runs/restarted
  resume_from: null
  pretrained_from: runs/source/model_script.pt
  source_format: script
  preserve_split: true
  refit_reference: false
  finetuner: full
```

For a different dataset change input or datasets and use the following as a starting point. Match architecture, layout, feature shapes, species order and target convention. Check reference offsets when changing theory level. Refit only when appropriate.

```yaml
trainer:
  out_dir: runs/transfer
  resume_from: null
  pretrained_from: runs/source/ckpt.pt
  source_format: checkpoint
  preserve_split: false
  refit_reference: true
  finetuner: lora
  rank: 8
  alpha: 16
optim:
  algorithm: adamw
  lr: 0.0001
  weight_decay: 0.0001
  schedule: plateau
  plateau: {factor: 0.5, patience: 8, min_lr: 0.000001}
```

| finetuner | Starting LR | What changes |
|---|---:|---|
| full | 3e-5 | All trainable parameters |
| head | 1e-4 | Fitting head only |
| lora | 1e-4 | Low-rank updates on eligible weight matrices |
| qlora | 5e-5 | Low-rank updates with frozen blockwise NF4 base matrices |

Start with full and LoRA on identical held-out data. Use head tuning as a low-cost baseline. QLoRA is experimental. It uses native packed NF4 blocks of 64 with per-block scales and dequantizes for computation. Memory savings depend on activation and derivative costs. Compare derivatives before and after quantization. Checkpoints retain adapter state for resume. Merged inference weights include the quantized approximation. A script restart cannot restore the original adapter optimizer.

## Diagnose clipping

Keep the batch size fixed for controlled trials. With a spatial trainer try `trainer.gradient_norm_interval: 50`, `trainer.print_detail: full` and `weight_schedule.w_grad_max: 1` to inspect task contributions without a large scheduled multiplier. Review pre-clip norms and each physical RMSE. Clipping limits the combined parameter gradient. It does not directly limit predicted atomic forces. Frequent clipping can accompany poor loss scaling or unusually hard batches.

Compare Adam with AdamW using the same split. For an alternative to plateau, set optim.schedule to warmup_cosine, optim.warmup_epochs to 5 and optim.min_lr to 1e-6 with more than five total epochs. Warmup moderates early steps. Neither optimizer guarantees less clipping. Validate local force errors, short-contact scans and MD stability separately.

```bash
mlp-qmmm config.yaml --strict-schema --check-config
mlp-qmmm config.yaml --strict-schema
```

## Exponential decay with validation-triggered LR restarts (0.4.2.post1)

Use the new `exponential_restart` schedule to reheat a run rather than reduce its
learning rate indefinitely. This is an optional scheduler; existing schedules
and presets retain their previous settings.

```yaml
optim:
  lr: 0.0003
  schedule: exponential_restart
  exponential_restart:
    factor: 0.99
    min_lr: 0.000001
    patience: 15
    threshold: 0.0
    restart_lr: 0.0002
    max_restarts: 3
trainer:
  monitor: val_unw
  early_stop_patience: 20
```

The scheduler monitors the same minimization metric as the BEST checkpoint
(`trainer.monitor`). Every completed epoch normally multiplies the LR by
`factor`, limited by `min_lr`. When `patience` consecutive epochs fail to improve
the last significant global best by more than the absolute `threshold`, it
sets the next epoch's LR to `restart_lr`. Null uses the original `optim.lr`.
Set threshold to zero for the literal strict BEST criterion. Positive thresholds
ignore small improvements for restart patience but never suppress saving the
absolute best model; improvements can accumulate relative to the last
significant best. For a monitor of `rmse:qm_grad`, the threshold is in the
trainer's internal physical eV/Å units, not the display units.

The selected restart LR must be above the minimum LR. If the current LR is
still at or above the chosen restart LR, decay continues until reheating will
actually increase the LR. A restart updates the LR-dependent loss-weight
reference so the gradient-weight multiplier returns to `w_grad_max`. If
`w_grad_max == w_ene`, objective weighting is unchanged. Model weights,
uncertainty parameters, Adam/AdamW momentum and variance, epoch number, and
dataset split are retained. No rollback occurs.

The global best score remains intact across restarts; the scheduler's
stagnation counter and the ordinary early-stop wait counter reset on a restart.
Ordinary early stopping is deferred while the restart budget remains; after
`max_restarts` it resumes. The explicit epoch limit and goal stopping still
apply. Set `max_restarts: 0` to disable reheating. Each restart is logged,
and epoch_metrics.jsonl contains the next LR, restart event, count, wait, and
weight reference. Full checkpoints contain controller state and the exact
evaluation LR/weight reference. Resume unchanged runs with `resume_from`.

To adopt this schedule in a run originally using exponential or another
scheduler, use `pretrained_from` with the desired checkpoint (usually the
absolute best checkpoint), `preserve_split: true`, and a new out_dir. This
starts a new optimization run (fresh optimizer, epoch count from 1); changing
the scheduler on strict `resume_from` is deliberately disallowed. Once the
new scheduler is running, its automatic restarts retain optimizer state.
MD stability and convergence still require validation.
