# Choosing a trainer in v0.4

| Layout | Original objective | Spatial objective |
| --- | --- | --- |
| Same QM species sequence | trainer-static | trainer-staticv4 (alias trainer0-staticv4) |
| Variable QM counts or compositions | trainer-flex | trainer-flexv4 |

Set `trainer.mode` in YAML or use the matching command. The unified `mlp-qmmm` command reads the mode from the configuration. Omitting the mode in an old file preserves the original trainer. Both objectives support DPMM, EIE-EGNN and EIE-EGNN v0.4 in the matching layout. For a legacy baseline use examples/trainer_static.yaml or examples/trainer_flex.yaml. For a controlled ablation, keep data, seed, model and targets identical and change the trainer using the studio. The six recommended files are named trainer_<architecture>.yaml.

## What is averaged

QM and MM Cartesian gradients have separate reductions. Adding MM sites does not divide the QM term by the total atom count. A large MM region can still dilute errors on a few nearby sites. The recommended objective combines energy, QM and MM losses with fixed coefficients 1, 10 and 10. They multiply losses with different units. Check parameter gradients before interpreting the coefficients as relative influence.

1. Compute the mean supervised component loss on each active atom. The recommended criterion is squared error.
2. Within each frame mix 80% mean QM error with 20% mean over the four largest QM atom errors. Use all available atoms if fewer than four qualify.
3. For MM use the nearest QM distance d in Å. Set w = f + (1 − f)/(1 + (d/r)^p), with mm_floor f = 0.05, mm_radius r = 5 Å and mm_power p = 4. Normalize by the sum of valid weights in that frame. Blend 90% of this result with 10% of the weighted mean over the 16 largest raw MM atom errors. The selected subset has its own denominator. No cutoff is applied to the environment by the loss. Many distant sites can still carry substantial total weight. Compare near and far errors on held-out data.
4. Average valid frames equally with both equal-frame settings enabled. Empty MM frames do not contribute to that target. With mm_equal_frame_weight disabled, each frame's MM objective is weighted by its valid component count. Masked rows never enter the top-k average. The NumPy adapter masks exactly zero charges by default. Review mm_charge_zero_eps if zero-charge sites carry meaningful labels.

Set qm_tail_fraction and mm_tail_fraction to zero and mm_distance_weighting to false for ordinary means. The distance weighting acts on MM gradient targets. Scalar ESP is separate. Use physically consistent, whole coordinates in the same image as the QM region. The distance calculation does not apply minimum-image wrapping.

## Diagnostics and cost

- Set spatial_metrics to true for validation and test RMSE by QM atomic number and by MM distance group (near includes the radius). These are ordinary component RMSE in physical units, eV/Å for Cartesian gradients. Empty groups have zero components and null RMSE. See spatial_metrics.jsonl and the spatial field of test_metrics.json when test data are available.
- For a diagnostic run set gradient_norm_interval to 100. The trainer logs the first batch of each epoch and every 100 batches thereafter. Norms are taken on model parameters after task weighting and before clipping, adaptive scaling or auxiliary scans. Zero disables this extra work.
- adaptive_balance is experimental and off by default. Each training batch rescales weighted losses by the mean nonzero task norm divided by each task norm, clipped to [0.25, 4]. It requires extra backward passes and cannot be combined with uncertainty weighting. Validation and reported base metrics keep fixed task definitions.
- NumPy max_mm null avoids padding every frame to the deployment capacity. Static collation pads to the current batch maximum. Packed runs use separate atom and pair budgets. With 60,000 active sites all remain in the input unless masked. This setting saves no padding when all frames already have the same size. Dense and packed EIE-EGNN can skip the charge derivative when scalar ESP supervision is omitted. Cartesian derivatives are still required for gradient supervision.
- Start in FP32 with automatic outlier removal off. Use small batches first. Increase batch size according to measured memory. Packed training has no five-input MD export. No hardware speedup has been measured.

## Portability and verification

No atom indices, metal identities, reaction coordinates or named species lists are required by these presets. The optional EIE-EGNN core uses a finite radius table. See EGNN_V04.md for supported elements, unit conventions and delta-learning restrictions. Include each deployed element in training. For mixed systems, verify compatible charge, spin and reference conventions. Use grouped splits. Energy labels alone cannot establish which local forces are accurate.

The CPU checks include all six presets with variable MM counts, N and S, synthetic training, masking, top-k losses, task norms, adaptive balancing and export checks. Browser checks cover configuration generation and evaluation. The multisystem test passed with zero loader workers in the build sandbox. Its two-worker run was blocked by IPC permissions. No production GPU timing, new MD trajectory or real-system retraining was performed. Check signed derivatives on shared frames, compare compression and stretch scans to reference calculations and test multiple short trajectories before production.
