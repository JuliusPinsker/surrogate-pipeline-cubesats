# Additional analyses of the thesis

These scripts produce the results of the thesis that are not part of `run_all.sh`:
the checks of Chapter 5, the feature-assignment check of Chapter 4 and the out-of-fold
breakdowns, permutation importance and figures of Chapter 6. They use the same dataset,
models, settings and folds as `train_surrogate.py`.

Copy the folder `analysis/` into the root of the repository (next to `common.py`) and run the
scripts from there, for example `python analysis/ch6_oof_predictions.py`. All outputs are
written to `analysis/output/`.

Order: run `ch6_oof_predictions.py` first. It writes `analysis/output/oof.npy`, which most
other Chapter 6 scripts read. `ch6_spatial_and_design_errors.py` writes the CSV files used by
`ch6_figures_b.py`.

| Script | Thesis result |
|---|---|
| `ch4_feature_assignment_check.py` | Table of the chosen and the opposite feature representation (Section 6.1) |
| `ch5_dataset_consistency.py` | Consistency checks of the published dataset (Section 5.5) |
| `ch5_sgp4_error_codes.py` | SGP4 error codes and propagation branches of all designs (Section 5.3) |
| `ch5_regeneration_check.py` | Regeneration of designs and labels (Section 5.7) |
| `ch5_timestep_diagnostics.py` | Gaps and accesses at 120 s and 30 s (Section 5.6) |
| `ch6_oof_predictions.py` | Out-of-fold predictions; accuracy by group and by regime (Sections 6.1 to 6.3) |
| `ch6_error_distribution_stats.py` | Distribution of the coverage errors (Section 6.1) |
| `ch6_error_histogram.py` | Figure of the coverage error distribution (Section 6.1) |
| `ch6_classifier_by_group.py` | Classifier decisions by sampling group (Section 6.2) |
| `ch6_spatial_and_design_errors.py` | Errors by latitude and by design (Sections 6.4 and 6.6) |
| `ch6_permutation_importance.py` | Permutation importance of single inputs (Section 6.5) |
| `ch6_permutation_importance_grouped.py` | Permutation importance of input groups (Section 6.5) |
| `ch6_permutation_intermittent.py` | Permutation importance on the intermittent points (Section 6.5) |
| `ch6_benchmark_details.py` | Details of the external benchmark (Section 6.9) |
| `ch6_figures_a.py`, `ch6_figures_b.py` | Figures of Chapter 6 |

The training scripts fit XGBoost models on all 969 000 rows, five times per target, and take
correspondingly long on a laptop.
