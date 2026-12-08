# MLP-QMMM | training, evaluation and configuration studios

An installable research package for static and packed QM/MM machine-learning potentials. The four neural architectures are self-contained. Training and evaluation are separate applications sharing only neutral frame, model, units, configuration and artifact contracts. Both YAML generators are independent client-side websites; no data uploads or server-side execution.

## Install

Use Python 3.10+ and the PyTorch build appropriate to your workstation or HPC node. Install in the existing environment:

```bash
python -m pip install -e '.[evaluation]'
```

For training only, use `python -m pip install -e .`. On offline HPC with dependencies and build tools already installed, use `python -m pip install --no-deps --no-build-isolation -e .`. Matplotlib is optional; disable `plots.enabled` when evaluating without it. Declared minimum dependency versions have not been exhaustively tested.

## Workflow

```bash
mlp-qmmm config.yaml --strict-schema --check-config
mlp-qmmm config.yaml
mlp-qmmm-test testing.yaml --check-config
mlp-qmmm-test testing.yaml
```

The training YAML selects `dpmm`, `dpmm_flex`, `egnn` or `egnn_flex`. The testing YAML only identifies the completed run and evaluation settings. It reconstructs the trained model, species map, layout and normalization from saved artifacts. Existing module entry points (`b_training`, `b_training_flex`, `c_testing`) remain available. See [trainer reference](docs/TRAINER_README.md), [architectures](docs/EGNN_README.md) and [testing reference](docs/TESTING.md).

### Synthetic end-to-end demo

```bash
python examples/make_demo.py --architecture egnn_flex --directory demo_data
mlp-qmmm demo_data/config.yaml
mlp-qmmm-test demo_data/run --device cpu
```

These tiny generated labels test mechanics, not scientific accuracy. Choose a new directory for a repeat run. Real datasets use your NumPy frame files or CHARMM MNDO97-MTS logs.

## Multisystem datasets (v0.3)

See [multisystem data and energy references](docs/MULTISYSTEM.md) and [`examples/trainer_multisystem.yaml`](examples/trainer_multisystem.yaml) for named sources, train-only atomic/system energy references, grouped splitting/filtering, balanced sampling and disk-backed storage. Old configurations continue to use the legacy path.

## Repository structure

```text
src/mlp_qmmm/
  a_parser.py                  adapter registry
  a_input_types/               format-specific reading and canonical labels
  b_nn_types/                  four self-contained models
  core/                        shared data/model/metric/schema/artifact contracts
  _training/                   config, batching, losses, optimization, reporting, engine
  _evaluation/                 config, artifact loading, data, inference, reporting, engine
  trainer_utils.py             legacy compatibility exports (no implementation)
  b_training.py                dense entry point
  b_training_flex.py           packed entry point
  c_testing.py                 evaluation entry point and compatibility exports
  __main__.py                  unified training CLI
  trainer_config_schema.json   training schema
  tester_config_schema.json    testing schema
web_src/                       editable HTML, CSS, JS for each studio
web/                           generated deployable files (both studios)
tools/                         deterministic web builder and regression runner
examples/                      YAML examples and demo generator
tests/                         integration, numerical and browser tests
docs/                          architecture, boundaries and validation logs
```

See [module boundaries and artifact contract](docs/WORKFLOW.md) for maintenance and migration details.

## Web studios

Open `web/standalone.html` (training) or `web/testing/standalone.html` (evaluation) directly in a browser. For hosting both:

```bash
python -m http.server 8000 --directory web
```

Visit `/` for training and `/testing/` for evaluation. The included Pages workflow publishes only `web/`. The standalone files also work independently, offline. The two backend schemas are authoritative for schema validation. The evaluator uses schema defaults directly; training retains runtime/layout-aware defaults and a regression check of overlapping explicit schema defaults. The browser validation is preliminary and cannot inspect your local HPC data.

Edit `web_src/`, the Python-side schema or efficient preset, then rebuild:

```bash
python tools/build_web.py
python tools/build_web.py --check
```

## Verification

```bash
python tools/check.py
# Also exercise both web generators (Playwright + Chromium required):
python -m pip install -e '.[evaluation,browser]'
python -m playwright install chromium
python tools/check.py --browser
```

Set `CHROMIUM_EXECUTABLE` if using a system browser. All six regression scripts passed in the build environment (Python 3.13, CPU PyTorch 2.10 and Chromium). See [validation](docs/VALIDATION.md). No CUDA/AMP performance, production scientific accuracy, public deployment or MD coupling claim is made.

## Migration and research limits

Merge this snapshot into your existing repository; preserve unreviewed files such as `d_dpmmcharmm.py`, GENESIS and CHARMM integration scripts, licensing and project-specific environment/build instructions. This is not a Git checkout of your full private repository. The minimal adapter registry is inherited from the previous reconstructed suite. The four model modules and three adapter/helper files are unchanged byte-for-byte in this refactor. Existing CLI commands, loss conventions and model parameter structures are preserved. New runs have a versioned `run_manifest.json`; old runs retain filename-based discovery. Do not use scaled/centered energy models directly for MD without restoring physical units. Random splitting is not trajectory/system-grouped and adapter outlier filtering is pre-split. DDP, exact restart, cached connectivity and deployment interfaces remain deferred. Load only trusted local model artifacts and custom code.
