# MLP-QMMM 0.4.2.post1 • Local workflow guide

## What to install

On the training machine install Python 3.10+, the correct PyTorch build for your GPU, and the included wheel. A CPU is sufficient for the smoke test. Run these commands from the extracted directory.

```bash
python -m pip install dist/mlp_qmmm-0.4.2.post1-py3-none-any.whl
mlp-qmmm actions
bash examples/agent_demo.sh
```

The demo writes demo42/ and refuses to overwrite it. It trains a small synthetic delta potential. It also generates a separate direct high-level recommendation to illustrate the two workflows. Its numerical results have no chemical interpretation.

For the full workflow you supply a simulation engine and QM backend, a converter producing NPZ and a controller to schedule work and enforce a persistent budget. Ollama can host a planner. Codex CLI can help develop or operate the controller. Neither is required for the numerical commands. This distribution contains no GENESIS integration, electronic structure program, scheduler or self-running LLM service.

## Data boundary

Use one unwrapped, consistently imaged frame per NPZ. No minimum-image or Ewald calculation is performed here. For profiling and acquisition provide qm_Z (N,), qm_coords (N,3), mm_coords (M,3), mm_Q (M,). For empty MM supply empty arrays or N_mm=0. Include N_qm and N_mm for trailing padding. Respect mm_type masks. For training include qm_idx, qm_Q and mm_idx as in docs/NUMPY_UNITS.md. Inspect a sample before launching jobs.

Add scalar system_id, trajectory_id, window_id, frame_id, md_step, time_ps, source_method and model_id where available. Keep their mapping to source files separately. Store direct DFTB labels as E_low, qm_grad_low and mm_grad_low. Use E_high, qm_grad_high and mm_grad_high for the higher-level reference. Energy labels must exclude umbrella bias. A model trained in diff mode still needs the baseline at deployment. Run a signed parity check with the actual simulation engine before accepting labels.

## Directory 1 • Describe and recommend

Save as low.yaml, adapting units to the converter. Defaults are eV, eV/Å, Å and positive energy derivatives. Only set force for actual forces.

```yaml
input: 'directory1/analysis/numpy/*.npz'
units: {energy_unit: hartree, gradient_unit: hartree/bohr, coordinate_unit: angstrom, input_gradient_type: force}
level: low
device: cuda
out_dir: directory2_0/training
```

```bash
mlp-qmmm profile low.yaml -o directory1/analysis/profile.json
mlp-qmmm recommend low.yaml -o directory2_0/training.yaml
mlp-qmmm directory2_0/training.yaml --strict-schema --check-config
```

Inspect frame counts, windows, gradient extremes, duplicate geometry hashes and species order. The environmental summaries use direct point charges without the Coulomb prefactor in e/Å and e/Å². They are geometric descriptors. Check the units of the original files independently. The profiler reads each frame individually and keeps scalar records. Its direct field calculation costs O(N × M) per frame.

The recommender chooses a preset by QM species sequence or explicit architecture, keeps consistently available gradient targets, and uses grouped trajectory splitting with three or more complete trajectory IDs. Otherwise check the random split for correlation. Supply truly independent IDs. Windows and trajectory IDs are different quantities. Named multisystem training should use the flex studio and explicit per-system entries. Review flags and exact duplicate geometries before requesting an automatic preset. Always inspect a generated config for missing gradient targets, batch size and target type.

## Directory 2 • Train and monitor

Use Studio section 06 to export a fresh ensemble job. Alternatively create one from a reviewed YAML.

```python
from pathlib import Path
import yaml
training = yaml.safe_load(Path("directory2_0/training.yaml").read_text())
job = dict(training=training, seeds=[42,123,456,789], out_dir="directory2_0/committee")
Path("committee.yaml").write_text(yaml.safe_dump(job))
```

```bash
mlp-qmmm ensemble committee.yaml -o directory2_0/result.json
```

Ensemble training runs sequentially with one split seed and independent initialization seeds. Partition indices and data hashes must match. Base data are shared. The implementation does not bootstrap frames. For a single candidate use mlp-qmmm train training.yaml. Use fresh paths for all outputs. Keep original folders when moving an ensemble or replace its absolute paths with an explicit runs list.

Pass a YAML with run_dir to inspect or diagnose. Read lineage.json, run.json and epoch_metrics.jsonl. The v4 interval trainer.gradient_norm_interval samples weighted task norms and cosine similarities. Zero disables the extra backward passes. The diagnostic flags frequent clipping and persistent gradient conflict heuristically. Keep trials controlled and compare one change at a time.

## Directory 3 • Analyze and select

Copy examples/agent/acquire.yaml and set device, input units, current budget and output paths. The same config works for analyze and acquire. The runs field accepts an ensemble.json path or a list of distinct run directories sharing physical targets. Frames here may have no labels.

```bash
mlp-qmmm analyze acquisition.yaml -o directory3_0/analysis.json
mlp-qmmm acquire acquisition.yaml -o directory3_0/selected.json
```

Use pairs with records such as {name: monitored, atoms: [0, 1], min: 0.7, max: 1.4} only for appropriate nonreactive pairs. These numbers illustrate syntax. Distances are Å and indices are zero-based QM rows. Optional minimum keys are min_qm and min_qm_mm. They apply globally to all corresponding pairs including bonded atoms. Only near-coincident contacts are flagged by default. Calibrate bounds for each system. Examine earlier frames preceding a failure. The selector skips flagged frames and retains nearby valid candidates.

Selection rotates across system/window groups. Each starts at peak QM derivative disagreement. Later picks combine relative disagreement with distance from earlier selections in standardized geometry and field summaries. Exact geometry hashes deduplicate the pool. Use exclude_reports with previous selection JSON and protected profile JSON paths. Similar frames are not guaranteed independent. The CSV provides source rows for an external converter.

The budget check requires used + reserve + count <= limit. It does not update a global ledger. A single controller must reserve unique jobs atomically, track pending and completed labels and protect the audit reserve across restarts. A short selection can return fewer rows than requested. Do not resubmit duplicate calculations.

## Fine-tuning and independent checks

Recalculate selected geometries externally. Verify method, charge, embedding, links, restraint exclusion, SCF status, signed gradients and frame identity. Load the parent run.json in Studio, choose fine-tuning on new data, switch the target from low_demean to high_demean and use the corresponding labels. Preserve model architecture and species. Set trainer.refit_reference to true for a new reference. Use generic qm_grad and mm_grad names or update level-specific loss keys. Write to directory2_1/training. Start with full and LoRA on identical splits.

```bash
mlp-qmmm finetune directory2_1/finetune.yaml
mlp-qmmm review examples/agent/review.yaml -o directory2_1/review.json
```

Adapt the illustrative thresholds before testing. Keep a separate calibration set and a protected final audit. Selection and calibration do not automatically prove independence. Use separate source directories and verify IDs against the training split and ancestry.

- predict returns physical energy and gradients for one NPZ.
- validate checks translation, one proper rotation and central differences on a large QM and MM gradient component per frame. It reports directional curvature and optional pair scans. Positive radial force pushes the pair apart. script_parity compares the normalized model_script.pt path after physical rescaling. The external engine and physical wrapper need separate verification.
- compare requires energy and QM gradients for the chosen level and evaluates each member on identical inputs. It reports energy RMSE, bias, frame-averaged component RMSE and peak atomic errors.
- calibrate requires an independent labeled ensemble dataset, error_threshold and increasing edges in eV/Å. Inspect counts and error exceedance by disagreement bin. Empty or sparse bins cannot establish confidence.
- review uses the best displacement error per tested component then takes the maximum over frames and regions. It checks gradient symmetry, error limits, geometry flags and optional script parity. Inspect the full step sweep and scans separately. Float32 cancellation can distort small steps.

The CLI returns JSON on stdout and progress on stderr. An output path saves JSON except recommend, which saves YAML. Nonzero exit indicates a command failure. A completed review may still reject the model. Inspect failures and next_action explicitly. From Python use mlp_qmmm.api functions with the same configuration dictionaries.

The strongest positive recommendation is eligible_for_external_md_screen. No command approves production. Require independent window restarts, timestep and energy consistency tests, sampling overlap, high-level checks and free-energy validation. Stop if unsupported environments persist after the label budget is exhausted. Freeze the Hamiltonian before accumulating production statistics.
