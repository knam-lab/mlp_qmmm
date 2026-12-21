# LR restart update — validation record

Version 0.4.2.post1 adds an optional exponential-restart schedule to the existing
v0.4.2 code. No architecture or preset changes are intended.

Checks completed in the build environment:
- Six dependency-free unit tests for strict/significant BEST tracking, patience,
  LR reheating and its limit, lower chosen restart target, saved controller
  state, configuration validation, minimum LR and disabled restarts.
- Python source compilation, JSON Schema meta-validation and restart sample validation.
- Generated training/testing studios match authored files and canonical schemas;
  generated training JavaScript passes Node syntax checking.
- Wheel builds without dependency downloads and ZIP integrity, version metadata,
  and inclusion of the updated trainer implementation/schema are checked.

Not executed: the real PyTorch training and checkpoint-resume integration
regression suite (PyTorch is not installed in the build environment), and the
browser-based Studio regression suite (Chromium executable is unavailable).
Both tests are included. Run `python tools/check.py --browser` from your
normal PyTorch/Playwright environment, or `python tests/test_lr_restart.py` and
`PYTHONPATH=src python tests/test_lr_restart_integration.py` for targeted checks.
No claim of validated GPU training or improved MD stability is made.
