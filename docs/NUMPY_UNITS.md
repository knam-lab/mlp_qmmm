# Independent raw input units for the NumPy adapter

```yaml
adapter: numpy_folder
adapter_kwargs:
  energy_mode: diff_demean
  energy_unit: hartree
  gradient_unit: hartree/bohr
  coordinate_unit: angstrom
  input_gradient_type: gradient
```

Select the actual raw NPZ conventions, not the reporting units. Supported energy units: `ev`, `kcal/mol`, `hartree`. Gradient units: `ev/angstrom`, `ev/bohr`, `kcal/mol/angstrom`, `kcal/mol/bohr`, `hartree/angstrom`, `hartree/bohr`. Coordinates: `angstrom`, `bohr`. `input_gradient_type: force` negates raw derivatives; `gradient` (default) does not. Charges are unchanged in elementary charge.

All raw energies are converted to eV in float64; Cartesian derivatives to eV/angstrom and coordinates to angstrom. The gradient conversion factor uses the denominator of `gradient_unit`, independently of `coordinate_unit`. Derived delta and ESP gradients are calculated afterwards. No changes to the physical energy normalization, loss, outlier algorithms or model mathematics. Resolved units and signed conversion factors appear in the parser summary (and verbose parsing output). Internal arrays are not necessarily float64: the existing coordinate and gradient storage remains float32. Raw energy labels already stored in float32 cannot regain lost precision.

Legacy presets `input_units: ev`, `kcalmol`, `hartreeA`, `hartreeB` still work. Each explicit setting overrides the corresponding legacy unit, while omitted settings inherit the preset. With neither specified, default raw units are engine units. The training HTML exports independent fields, and migrates imported legacy NumPy JSON configurations. For external evaluation, put the same independent fields under `dataset.adapter_kwargs`; the old `dataset.input_units` remains a fallback. Saved test archives are already converted, and must not be converted again. Parsed NumPy exports likewise require engine units and `gradient` when reloaded.

All four gradient arrays (high/low QM/MM) must share the same raw unit and sign. Both energies must share a unit, and both coordinate arrays must share a unit. If different levels or regions have different conventions, correct them at extraction before using this adapter. The adapter does not detect units or sign from numerical values. Verify against same-Hamiltonian finite differences before training. Regenerate parsed data and start a fresh training run after changing conventions.

Run `PYTHONPATH=src python tests/test_numpy_units.py` from the repository root for CPU unit regression checks. Build the websites with `python tools/build_web.py` and verify with `python tools/build_web.py --check`.
