# MLP-QMMM | training, evaluation and configuration studios

An installable research package for static and packed QM/MM machine-learning potentials. The four neural architectures are self-contained. Training and evaluation are separate applications sharing only neutral frame, model, units, configuration and artifact contracts. Both YAML generators are independent client-side websites; no data uploads or server-side execution.

## Install

Use Python 3.10+ and the PyTorch build appropriate to your workstation or HPC node. Install in the existing environment:

```bash
# Install appropriate python and pytorch based on CUDA version on the machine
conda create -n mlpqmmmenv python==3.13   # for most of cuda 12
conda activate mlpqmmmenv
# cd to cloned repo
python -m pip install -e .
```

## Workflow

```bash
mlp-qmmm config.yaml --strict-schema --check-config
mlp-qmmm config.yaml
mlp-qmmm-test testing.yaml --check-config
mlp-qmmm-test testing.yaml
```

The training YAML selects `dpmm`, `dpmm_flex`, `egnn` or `egnn_flex`. The testing YAML only identifies the completed run and evaluation settings. It reconstructs the trained model, species map, layout and normalization from saved artifacts. Existing module entry points (`b_training`, `b_training_flex`, `c_testing`) remain available. See [trainer reference](docs/TRAINER_README.md), [architectures](docs/EGNN_README.md) and [testing reference](docs/TESTING.md).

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

Open `web/standalone.html` (training) or `web/testing/standalone.html` (evaluation) directly in a browser. This will provide a web GUI to setup the yaml config file.
