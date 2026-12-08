# Restart and fine-tuning

Both the static and flexible trainers share the same restart implementation. Use a full training checkpoint produced by the v0.2 trainer (`last.pt`, `ckpt.pt` or `best.pt`), not `model_state.pt` or `model_script.pt`. Load only checkpoints you trust. Checkpoints are loaded on the CPU using `weights_only=True` before state is restored to the selected device.

## Resume an interrupted run

Copy the original training YAML (prefer `config_input.yml`), keep its model, input, parser, loss, optimizer, sampling and other training settings unchanged, and edit the trainer section:

```yaml
trainer:
  # Keep all other original trainer options.
  out_dir: runs/dpmm_continued
  resume_from: runs/dpmm/last.pt
  pretrained_from: null
  overwrite: false
  epochs: 500
  save_last: true
```

Remove the old explicit `save_path` and `progress_txt` entries, or set them to new paths. Use a new empty output directory. Original checkpoint files are never overwritten by continuation. Keep the original best checkpoint and logs alongside `last.pt`. Relative paths are resolved from the working directory as in ordinary training.

Run `mlp-qmmm resumed.yaml --strict-schema` (or the existing static/flexible Python module entry point). `epochs` is the **total** epoch limit, not the number of additional epochs. For example, a checkpoint at epoch 100 resumes at epoch 101. With OneCycle, the original total epoch count must remain unchanged, because the schedule was constructed for that horizon. Other schedulers allow extending the epoch limit. Early-stopping and goal-stop counters are restored in new checkpoints; a run whose stop condition has already been reached may stop again soon. Use fine-tuning for a fresh stopping policy.

The continuation restores model, Adam, scheduler, AMP scaler, uncertainty weights, split, species ordering, energy normalization, RNG states and best/early-stop counters. Existing metric rows up to the checkpoint epoch are copied to the new log when available. `last.pt` is the latest completed epoch. An older best checkpoint can be used to branch from that epoch instead. At the end, test/export still use the best model (including the earlier best if no resumed epoch improves it).

The new checkpoint records a SHA-256 fingerprint of the parsed numeric arrays. Resume checks the dataset, split, configuration and normalization for compatibility. Legacy checkpoints lack the fingerprint and RNG/stopping state: these states cannot be recovered exactly, and warnings are printed. The saved split, normalization and source order (if the original split JSON exists) are checked. Keep the data unchanged. Restart is at epoch boundaries, not mid-batch. CPU tests reproduce the exact uninterrupted parameter trajectory with zero DataLoader workers; bitwise equality is not guaranteed across devices, library versions, nondeterministic GPU kernels or restarted persistent workers.

## Initialize a new run from pretrained weights

```yaml
trainer:
  # Keep the rest of the new training configuration.
  out_dir: runs/dpmm_finetune
  pretrained_from: runs/dpmm/ckpt.pt
  resume_from: null
  overwrite: false
  epochs: 100
optim:
  lr: 0.0001
```

You may change the input dataset, optimizer, losses and batch size. The resolved architecture and species vocabulary/order must match, and the energy mode must remain the same. The original energy normalization (reference and scale) is reused intentionally, preserving the physical meaning of pretrained outputs; it is recorded with `fit_source: checkpoint`. Adam, LR scheduler, AMP and uncertainty state start fresh; the split and stopping counters are new. This is not a conversion between high-level and delta-learning models, or between static and flexible models. In particular, do not use a checkpoint trained with incorrect labels as though it were a validated potential.

## Regression tests

```bash
PYTHONPATH=src python tests/test_restart.py
python tools/build_web.py --check
```

The Training Studio exposes `resume_from` and `pretrained_from` as optional, mutually exclusive paths. Blank fields use normal fresh training.
