"""End-to-end validation script for the regional OrbitPy coverage pipeline.

Run this first to verify the entire pipeline works with real OrbitPy:

    python src/run_test.py          (from the project root)
    python run_test.py              (from inside src/)
"""

import math
import os
import shutil
import sys

try:
    from .constellation_builder import build_constellation
    from .metric_calculator import compute_metrics, print_access_file_sample
    from .orbitpy_runner import run_simulation
    from .region_config import get_region_config
except ImportError:
    from constellation_builder import build_constellation
    from metric_calculator import compute_metrics, print_access_file_sample
    from orbitpy_runner import run_simulation
    from region_config import get_region_config


def main():
    """Run a one-shot integration test of the full pipeline."""
    print("=" * 60)
    print("OrbitPy Regional Coverage Pipeline - Integration Test")
    print("=" * 60)

    # ---- Step 1: Build region config ----
    print("\n[1/5] Building region config (Europe 45-70N, -10 to 40E) ...")
    region_cfg = get_region_config()
    print("  region_name           = {}".format(region_cfg["region_name"]))
    print("  lat_lower / lat_upper = {} / {}".format(region_cfg["lat_lower"], region_cfg["lat_upper"]))
    print("  lon_lower / lon_upper = {} / {}".format(region_cfg["lon_lower"], region_cfg["lon_upper"]))
    print("  grid_resolution_deg   = {}".format(region_cfg["grid_resolution_deg"]))
    print("  simulation_duration   = {} days".format(region_cfg["simulation_duration_days"]))

    # ---- Step 2: Build constellation ----
    print("\n[2/5] Building 6-satellite constellation (sma=7078, ecc=0.001, inc=53, 3 planes) ...")
    satellites = build_constellation(
        sma=7078.0,
        ecc=0.001,
        inc=53.0,
        num_sats=6,
        num_planes=3,
        aop=0.0,
    )
    print("  Created {} satellite(s).".format(len(satellites)))
    for i, sat in enumerate(satellites):
        s = sat["state"]
        print(
            "  sat_{}: raan={:.1f}, ta={:.1f}".format(i, s["raan"], s["ta"])
        )

    # ---- Step 3: Run OrbitPy simulation ----
    # Determine output directory relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    output_dir = os.path.join(project_root, "data", "pipeline_test_output")

    # Clean previous run
    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)

    print("\n[3/5] Running OrbitPy GRID COVERAGE simulation ...")
    print("  Output directory: {}".format(output_dir))

    used_output_dir = run_simulation(
        satellites=satellites,
        region_config=region_cfg,
        output_dir=output_dir,
    )
    if used_output_dir is None:
        print("\nFATAL: run_simulation returned None.")
        print("Check the [orbitpy_runner] messages above for details.")
        sys.exit(1)

    # ---- Step 4: Print raw access file ----
    print("\n[4/5] Printing raw access file sample ...")
    sample_file = print_access_file_sample(used_output_dir, num_lines=15)
    if sample_file is None:
        print("\nFATAL: No access file found to print sample output.")
        sys.exit(1)

    # ---- Step 5: Compute metrics ----
    print("[5/5] Computing coverage metrics ...")
    metrics = compute_metrics(
        output_dir=used_output_dir,
        simulation_duration_days=float(region_cfg["simulation_duration_days"]),
    )

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print("  coverage_pct    : {:.4f} %".format(float(metrics["coverage_pct"])))
    print("  max_gap_min     : {:.4f} min".format(float(metrics["max_gap_min"])))
    print("  mean_revisit_min: {:.4f} min".format(float(metrics["mean_revisit_min"])))

    # ---- Validation ----
    errors = []
    if float(metrics["coverage_pct"]) <= 0.0:
        errors.append(
            "coverage_pct is 0.0 — coverage output is likely invalid."
        )
    for key in ["coverage_pct", "max_gap_min", "mean_revisit_min"]:
        if not math.isfinite(float(metrics[key])):
            errors.append("Metric '{}' is non-finite: {}".format(key, metrics[key]))

    if errors:
        print("\nVALIDATION FAILED:")
        for err in errors:
            print("  - {}".format(err))
        sys.exit(1)

    print("\nPIPELINE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
