#!/bin/bash
# runs every evaluation of the thesis on training_data2.csv and writes one text file per part
# into results/, plus results/run_log.txt with start, end and return code of every part.
# the dataset itself is made by generate_cells.py (several hours), this script does not relabel it.
#
#   ./run_all.sh                 all parts in order (several hours on two cores)
#   ./run_all.sh tuning accuracy only the named parts, appended to the existing log
set -u
cd "$(dirname "$0")"
mkdir -p results analysis/output
LOG=results/run_log.txt

PARTS=(verify_physics timestep_sensitivity tuning tuning_summary accuracy gap_forms gap_breakdown
       leave_group_out real_anchors runtime learning_curve global_generalisation
       ch5_dataset_consistency ch5_regeneration_check ch5_closure_check ch5_sgp4_error_codes
       ch5_timestep_diagnostics ch6_oof_predictions ch6_error_distribution_stats
       ch6_classifier_by_group ch6_spatial_and_design_errors ch6_longitude_structure
       ch6_permutation_grouped ch6_permutation_intermittent ch6_benchmark_details
       ch6_global_breakdown ch6_design_spread ch6_further_details)

command_of() {
    case $1 in
        verify_physics)        echo "python verify_physics.py" ;;
        timestep_sensitivity)  echo "python timestep_sensitivity.py" ;;
        tuning)                echo "python tune.py" ;;
        tuning_summary)        echo "python analysis/ch4_tuning_summary.py" ;;
        accuracy)              echo "python train_surrogate.py acc" ;;
        gap_forms)             echo "python train_surrogate.py gaps" ;;
        gap_breakdown)         echo "python gap_breakdown.py" ;;
        leave_group_out)       echo "python train_surrogate.py lgo" ;;
        real_anchors)          echo "python evaluate_real_anchors.py" ;;
        runtime)               echo "python train_surrogate.py bench" ;;
        learning_curve)        echo "python learning_curve.py" ;;
        global_generalisation) echo "python global_generalisation.py" ;;
        ch6_permutation_grouped) echo "python analysis/ch6_permutation_importance_grouped.py" ;;
        ch5_*|ch6_*)           echo "python analysis/$1.py" ;;
        *)                     echo "" ;;
    esac
}

if [ $# -eq 0 ]; then
    : > "$LOG"
    set -- "${PARTS[@]}"
    rm -f results/environment.txt
fi

# software versions and checksum of the dataset, written once per run
if [ ! -f results/environment.txt ]; then
    python - > results/environment.txt <<'EOF'
import platform, os, numpy, pandas, scipy, sgp4, skyfield, xgboost, sklearn
for m in (numpy, pandas, scipy, sgp4, skyfield, xgboost, sklearn):
    print(m.__name__, m.__version__)
print("Python", platform.python_version())
print("cpus", os.cpu_count())
EOF
    md5sum training_data2.csv >> results/environment.txt
fi

for name in "$@"; do
    cmd=$(command_of "$name")
    if [ -z "$cmd" ]; then echo "unknown part: $name" >&2; exit 1; fi
    echo "=== START $name $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
    t0=$(date +%s)
    $cmd > "results/$name.txt" 2>&1
    rc=$?
    echo "=== END $name rc=$rc $(( $(date +%s) - t0 ))s" >> "$LOG"
done
[ $# -gt 0 ] && echo "DONE $* $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
