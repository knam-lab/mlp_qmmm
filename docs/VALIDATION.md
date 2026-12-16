# Build validation

Actual checks performed in the build environment (Python 3.13, CPU PyTorch 2.10, Chromium):

- Editable package installation with existing dependencies, without dependency downloads.
- `test_trainers.py`: all four architectures, four scheduler modes, two-epoch gradient training, masks, normalization, rotated evaluation, checkpoints, high/low-only labels, no-test split, goal stop, CHARMM + NumPy registry/adapter integration.
- `test_egnn_equivalence.py`: static/packed FP32/FP64, optional features, symmetry, finite differences, empty environments, smooth cutoff and static TorchScript.
- `test_web.py`: 75 generated configurations passed backend JSON Schema and resolver checks; invalid input gating, multi-path YAML, scientific notation, YAML/JSON export Blob contents, editable JSON round trip and mobile-width layout passed. Browser tested with the actual standalone HTML inserted into Chromium; live hosted navigation was not tested due to environment restrictions.
- Example YAML strict schema and resolver checks for both layouts.
- End-to-end installed CLI run using `examples/make_demo.py` with the flexible E-GNN, two epochs and held-out evaluation.

Not validated: production scientific accuracy, CUDA/AMP execution, GPU scaling, public hosting or existing downstream testing/MD interfaces. The provided registry reconstructs the two public functions used by the adapters, not a byte-for-byte copy of the unavailable original source.

## v0.2 boundary refactor

All six executable regression scripts returned exit status 0 using the source checkout. Logs in `verification/refactor/` cover the four training/evaluation models, normalized RMSE agreement, checkpoint and static TorchScript, E-GNN symmetry and finite differences, 75 training GUI configurations and 10 evaluation GUI configurations, independent module imports, schema drift, relative manifest references, relocation and custom best checkpoint discovery, missing artifact handling, incomplete runs, normalization disagreement, legacy fallback and evaluation overwrite safety. The adapter and architecture source files were not modified by this refactor. Earlier historical logs are retained separately. Production GPU, scientific accuracy, public deployment, MD bridge, and exact recovery from interruption are not verified.
