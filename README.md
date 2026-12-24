# MLP-QMMM 0.9.0

Two command-line applications, six standalone architectures and two offline configuration pages. This is a research build. Numerical checks cover synthetic CPU workloads. Establish physical accuracy and MD stability on your own system before production use.

## Quick start

Use a fresh environment. The tested combination is Python 3.12 and PyTorch 2.8.0 CPU. Install the PyTorch build matching your machine first. The MD exporter uses torch.jit.script, which was unavailable in the tested 2.16 environment.

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python tools/demo.py
mlp-qmmm-train examples/quickstart.yaml --pause-after 1
mlp-qmmm-test runs/demo --split val --output reports/interrupted
mlp-qmmm-train --resume runs/demo
mlp-qmmm-test runs/demo --export-md --output reports/final
~~~

Run these commands from the extracted source directory. With the wheel, replace the second line with `python -m pip install mlp_qmmm-0.9.0-py3-none-any.whl`. The demo creates a new dataset directory with 20 synthetic frames. Use new output locations for each experiment. Use --dry-run for configuration and resource checks. The actual data map is produced during preparation.

Open `trainer.html` and `tester.html` directly. They work offline. Their downloads are JSON-formatted YAML, accepted by both CLI programs. For the tester, run `mlp-qmmm-test --config Tester.yaml`. The offline importer accepts JSON-formatted saved profiles. The CLI also reads handwritten YAML. Run `python -m mlp_qmmm.ui.build` in a writable source installation after changing the presets or installing an extension.

## Model and trainer selection

| Architecture prefix | Architecture | Training layout |
|---|---|---|
| dpmm | INvariant DeepPotMM 0.1.0 | static or flex |
| eie-egnn | EquivariantGNN 0.2.0 | static or flex |
| eie-egnn-v5 | EGNN 0.8.0rc1 | static or flex |