# Offline studios

Open standalone.html for training and testing/standalone.html for evaluation. Choose the architecture and energy target, then apply recommended settings. Check the paths, device, species, units and sign convention. Select the original or v4 trainer for the current layout. Review the gradient weighting section before downloading YAML. The recommended presets leave system-specific guards empty. For a delta fit retain the reference Hamiltonian at deployment.

Run `mlp-qmmm config.yaml --strict-schema --check-config` before training. This checks configuration only. See ../docs/TRAINERS_V04.md for expected outputs. Edit ../web_src and run `python tools/build_web.py` from the project root to regenerate both studios.

For multi-directory datasets select a flex architecture. Use the cleanup option to export physical NPZ frames. Load run.json to restore settings for resume, same-data restart or fine-tuning. See ../docs/RESTART.md for compatibility and migration.
