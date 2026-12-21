# MLP-QMMM 0.4.2.post1

 
See [the workflow guide](docs/AGENT_WORKFLOW.md) for the NPZ commands, ensemble workflow and independent screening. Run `bash examples/agent_demo.sh` after installation for a CPU smoke test.

Environment-Integrated Embedding (EIE) for QM/MM energies and their derivatives. Models, data adapters, training, evaluation and optional simulation interfaces are separate. The training workflow requires no MD engine.

## Quick start

Use Python 3.10+ with a PyTorch build for your hardware. From the unpacked directory run

```bash
python -m pip install dist/mlp_qmmm-0.4.2.post1-py3-none-any.whl
mlp-qmmm examples/trainer_eie-egnn-v04.yaml --strict-schema --check-config
```

For development use `python -m pip install -e '.[test]'`. Open **web/standalone.html** locally. Choose a model and target, apply recommendations, check the data paths, units, force sign, losses and output directory, then save YAML. The config check does not read the data.

```bash
mlp-qmmm config.yaml --strict-schema --check-config
mlp-qmmm config.yaml --strict-schema
```

| Architecture | Fixed order | Packed, variable composition |
|---|---|---|
| DPMM | dpmm | dpmm-flex |
| EIE-EGNN, original | eie-egnn | eie-egnn-flex |
| EIE-EGNN v0.4 | eie-egnn-v04 | eie-egnn-v04-flex |
| Original trainer | trainer-static | trainer-flex |
| Spatial trainer | trainer-staticv4 | trainer-flexv4 |

The original EIEGNNEquivariant implementation and original trainer are available via the legacy controls and examples/trainer_static.yaml and examples/trainer_flex.yaml. Older architecture IDs and class aliases remain readable. Preserve the original settings when reproducing a fit. The six architecture-specific YAML files are starting points for new fits.

- [Data cleanup, resume, fine-tuning and migration](docs/RESTART.md)
- [Input units](docs/NUMPY_UNITS.md) and [multiple systems](docs/MULTISYSTEM.md)
- [EIE-EGNN v0.4](docs/EGNN_V04.md), [optional priors](docs/MD_STABILITY.md) and [training metrics](docs/TRAINERS_V04.md)
- [Evaluation](docs/TESTING.md) and [module boundaries](docs/WORKFLOW.md)

The evaluation studio is web/testing/standalone.html. Use the evaluation extra for plots. Rebuild both studios using `python tools/build_web.py`. Run regression checks using `python tools/check.py`. Browser checks additionally require Playwright and Chromium. Verify signed derivatives, energy references and short independent trajectories before relying on an exported potential.

### New optional LR restart schedule

Version 0.4.2.post1 adds `optim.schedule: exponential_restart`, an exponential
decay schedule with a configurable validation-BEST stagnation trigger. See
[LR restart settings](docs/RESTART.md#exponential-decay-with-validation-triggered-lr-restarts-042post1).
The option is included in the training Web Studio and strict JSON Schema.
