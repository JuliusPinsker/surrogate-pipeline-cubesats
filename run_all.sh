#!/bin/bash
# runs every evaluation of the thesis on training_data2.csv and writes one text file per part
# into results/, plus results/run_log.txt with start, end and return code of every part.
# the dataset itself is made by generate_cells.py (several hours), this script does not relabel it.
set -u
cd "$(dirname "$0")"
mkdir -p results analysis/output
LOG=results/run_log.txt
: > "$LOG"

python - > results/environment.txt <<'EOF'
import platform, os, numpy, pandas, scipy, sgp4, skyfield, xgboost, sklearn
for m in (numpy, pandas, scipy, sgp4, skyfield, xgboost, sklearn):
    print(m.__name__, m.__version__)
print("Python", platform.python_version())
print("cpus", os.cpu_count())
EOF
md5sum training_data2.csv >> results/environment.txt

run() {
    # run <name> <command...>: output to results/<name>.txt, timing to the log
    local name=$1; shift
    echo "=== START $name $(date +%H:%M:%S)" >> "$LOG"
    local t0=$(date +%s)
    "$@" > "results/$name.txt" 2>&1
    local rc=$?
    echo "=== END $name rc=$rc $(( $(date +%s) - t0 ))s" >> "$LOG"
}

run verify_physics          python verify_physics.py
run timestep_sensitivity    python timestep_sensitivity.py
run tuning                  python tune.py
run tuning_summary          python analysis/ch4_tuning_summary.py
run accuracy                python train_surrogate.py acc
run gap_forms               python train_surrogate.py gaps
run gap_breakdown           python gap_breakdown.py
run leave_group_out         python train_surrogate.py lgo
run real_anchors            python evaluate_real_anchors.py
run runtime                 python train_surrogate.py bench
run learning_curve          python learning_curve.py
run global_generalisation   python global_generalisation.py

# chapter 5 checks and chapter 6 analyses (oof predictions first, the others read them)
run ch5_dataset_consistency       python analysis/ch5_dataset_consistency.py
run ch5_regeneration_check        python analysis/ch5_regeneration_check.py
run ch5_closure_check             python analysis/ch5_closure_check.py
run ch5_sgp4_error_codes          python analysis/ch5_sgp4_error_codes.py
run ch5_timestep_diagnostics      python analysis/ch5_timestep_diagnostics.py
run ch6_oof_predictions           python analysis/ch6_oof_predictions.py
run ch6_error_distribution_stats  python analysis/ch6_error_distribution_stats.py
run ch6_classifier_by_group       python analysis/ch6_classifier_by_group.py
run ch6_spatial_and_design_errors python analysis/ch6_spatial_and_design_errors.py
run ch6_longitude_structure       python analysis/ch6_longitude_structure.py
run ch6_permutation_grouped       python analysis/ch6_permutation_importance_grouped.py
run ch6_permutation_intermittent  python analysis/ch6_permutation_intermittent.py
run ch6_benchmark_details         python analysis/ch6_benchmark_details.py
echo "ALL DONE $(date +%H:%M:%S)" >> "$LOG"
