# Additional analyses of the thesis

These scripts produce the checks of Chapter 5 and the breakdowns of Chapter 6 that go beyond the
main evaluation scripts in the repository root. They use the same dataset, models, settings, folds
and stored choices (`results/tuning.json`) as `train_surrogate.py`.

All of them are parts of `run_all.sh` and are normally run through it, for example
`./run_all.sh ch6_oof_predictions ch6_classifier_by_group`. Each part writes its printed output to
`results/<part>.txt`; files that other scripts or the figures read are written to `analysis/output/`.

Order: `ch6_oof_predictions.py` must run before the other Chapter 6 scripts, because it writes
`analysis/output/oof.npy`. `ch6_spatial_and_design_errors.py` writes `design_level.csv`, which
`ch6_design_spread.py`, `ch6_further_details.py` and the figures read. `ch6_global_breakdown.py` needs the output of
`global_generalisation.py`, and `ch6_benchmark_details.py` the output of `evaluate_real_anchors.py`.

| Script | Thesis result |
|---|---|
| `ch4_tuning_summary.py` | Choices of the nested procedure and every inner score (Section 6.1, Appendix A) |
| `ch5_dataset_consistency.py` | Consistency checks of the published dataset (Section 5.5) |
| `ch5_closure_check.py` | Closure of the repeat ground tracks, placement over the target, common track, Molniya apogees (Section 5.5) |
| `ch5_sgp4_error_codes.py` | SGP4 error codes and propagation branches of all designs (Section 5.3) |
| `ch5_regeneration_check.py` | Regeneration of all designs and of the labels of eight designs (Section 5.7) |
| `ch5_timestep_diagnostics.py` | Numbers of gaps and accesses at steps of 120 s and 30 s (Section 5.6) |
| `ch6_oof_predictions.py` | Out-of-fold predictions; accuracy by group and by regime (Sections 6.2 to 6.4) |
| `ch6_error_distribution_stats.py` | Distribution of the coverage errors, predictions outside the possible range (Section 6.2) |
| `ch6_classifier_by_group.py` | Classifier decisions by sampling group (Section 6.3) |
| `ch6_spatial_and_design_errors.py` | Errors by latitude and by design, design-level accuracy (Sections 6.2, 6.5 and 6.7) |
| `ch6_longitude_structure.py` | Structure of the labels and of the predictions along the longitude (Section 6.5) |
| `ch6_permutation_importance_grouped.py` | Permutation importance of the input groups (Section 6.6) |
| `ch6_permutation_intermittent.py` | Permutation importance on the intermittent points (Section 6.6) |
| `ch6_design_spread.py` | Spread of the satellites of every Walker design (Section 6.7) |
| `ch6_benchmark_details.py` | Details of the external benchmark, points without access of every constellation (Section 6.10) |
| `ch6_global_breakdown.py` | Global grid by sampling group and band of latitude (Section 6.11) |
| `ch6_further_details.py` | Predictions outside the possible range, design-level accuracy, misassigned and missed points, mean gap within the intermittent regime, errors by row of latitude, plane structure, latitude profiles (Sections 6.2 to 6.7) |

The figures are made by the `fig_*.py` scripts, which `FIGURES.md` describes.

The training scripts fit XGBoost models on all 969 000 rows, several times per target, and take
correspondingly long on a laptop; `results/run_log.txt` lists the running times of the thesis run.
