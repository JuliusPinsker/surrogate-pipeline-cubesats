"""Generate a coverage dataset by running many sampled simulations.

Phase 1 LEO dataset — parameter ranges chosen to produce meaningful coverage
variation over the European target region (45-70N).  Coverage at LEO altitudes
is sensitive to satellite count, inclination, and altitude, producing a good
spread of output values for ML training.
"""

import datetime
import json
import os
import shutil
import traceback

import numpy as np
import pandas as pd
from scipy.stats import qmc

try:
    from .constellation_builder import build_constellation
    from .metric_calculator import compute_metrics
    from .orbitpy_runner import run_simulation
    from .region_config import get_region_config
except ImportError:
    from constellation_builder import build_constellation
    from metric_calculator import compute_metrics
    from orbitpy_runner import run_simulation
    from region_config import get_region_config


# Physical constants
EARTH_RADIUS_KM = 6378.137
MIN_PERIGEE_ALT_KM = 200.0  # Minimum safe perigee altitude

# Phase 1 LEO parameter ranges
PARAM_RANGES = {
    "sma_km":       (6778.0, 7578.0),   # altitude ~400-1200 km
    "ecc":          (0.0,    0.05),      # near-circular, safe for LEO
    "inc_deg":      (40.0,   100.0),     # orbits that reach Europe (45-70N)
    "num_sats":     (3,      50),
    "num_planes":   (1,      10),
    "aop_deg":      (0.0,    360.0),
}


def _normalize_path(path_value):
    """Return a clean absolute path."""
    if path_value is None:
        raise ValueError("Path cannot be None.")

    path_text = str(path_value).strip()
    if not path_text:
        raise ValueError("Path cannot be empty.")

    if os.name == "nt":
        lowered = path_text.lower()
        if (lowered.startswith("/mnt/") and len(path_text) > 7
                and path_text[5].isalpha() and path_text[6] == "/"):
            drive_letter = path_text[5].upper()
            suffix = path_text[7:]
            path_text = "{}:/{}".format(drive_letter, suffix)

    return os.path.abspath(os.path.normpath(path_text))


def _ensure_parent_dir(file_path):
    """Create parent directory for file_path if needed."""
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _adjust_integer_params(num_sats, num_planes):
    """Clamp integer params to valid ranges and enforce plane constraints."""
    num_sats = int(round(num_sats))
    num_planes = int(round(num_planes))

    num_sats = max(PARAM_RANGES["num_sats"][0], min(PARAM_RANGES["num_sats"][1], num_sats))
    num_planes = max(PARAM_RANGES["num_planes"][0], min(PARAM_RANGES["num_planes"][1], num_planes))

    if num_planes > num_sats:
        num_planes = num_sats

    # build_constellation distributes evenly and needs divisibility.
    if num_sats % num_planes != 0:
        lower_multiple = num_sats - (num_sats % num_planes)
        upper_multiple = lower_multiple + num_planes

        max_sats = PARAM_RANGES["num_sats"][1]
        candidates = []
        if lower_multiple >= PARAM_RANGES["num_sats"][0]:
            candidates.append(lower_multiple)
        if upper_multiple <= max_sats:
            candidates.append(upper_multiple)

        if candidates:
            num_sats = min(candidates, key=lambda candidate: abs(candidate - num_sats))
        else:
            num_planes = 1

    return num_sats, num_planes


def _clamp_eccentricity_for_perigee(sma, ecc):
    """Ensure perigee altitude stays above MIN_PERIGEE_ALT_KM.

    For high-eccentricity orbits, the SMA must be large enough that
    perigee = SMA*(1-e) > Earth_radius + min_altitude.
    If the sampled (sma, ecc) violates this, we clamp ecc downward.

    Returns
    -------
    float
        Clamped eccentricity value.
    """
    min_perigee_km = EARTH_RADIUS_KM + MIN_PERIGEE_ALT_KM  # ~6578 km
    perigee_km = sma * (1.0 - ecc)

    if perigee_km < min_perigee_km:
        max_safe_ecc = 1.0 - (min_perigee_km / sma)
        max_safe_ecc = max(0.0, max_safe_ecc)

        print(
            "[dataset_generator] Clamping ecc from {:.4f} to {:.4f} "
            "(sma={:.1f} km, perigee would have been {:.1f} km)".format(
                ecc, max_safe_ecc, sma, perigee_km
            )
        )
        return max_safe_ecc

    return ecc


def _generate_lhs_samples(num_samples, seed=42):
    """Generate Latin Hypercube samples across Phase 1 LEO orbital ranges.

    Phase 1 LEO dataset — parameter ranges chosen to produce meaningful
    coverage variation over the European target region (45-70N).  Coverage
    at LEO altitudes is sensitive to satellite count, inclination, and
    altitude, producing a good spread of output values for ML training.

    Dimensions: [sma, ecc, inc, num_sats, num_planes, aop]
    """
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    unit_samples = sampler.random(n=num_samples)

    lower_bounds = np.array([
        PARAM_RANGES["sma_km"][0],
        PARAM_RANGES["ecc"][0],
        PARAM_RANGES["inc_deg"][0],
        PARAM_RANGES["num_sats"][0],
        PARAM_RANGES["num_planes"][0],
        PARAM_RANGES["aop_deg"][0],
    ])
    upper_bounds = np.array([
        PARAM_RANGES["sma_km"][1],
        PARAM_RANGES["ecc"][1],
        PARAM_RANGES["inc_deg"][1],
        PARAM_RANGES["num_sats"][1],
        PARAM_RANGES["num_planes"][1],
        PARAM_RANGES["aop_deg"][1],
    ])
    scaled_samples = qmc.scale(unit_samples, lower_bounds, upper_bounds)

    samples = []
    for row in scaled_samples:
        sma = float(row[0])
        ecc = float(row[1])
        inc = float(row[2])
        num_sats, num_planes = _adjust_integer_params(row[3], row[4])

        # Safety: ensure perigee stays above MIN_PERIGEE_ALT_KM
        ecc = _clamp_eccentricity_for_perigee(sma, ecc)

        samples.append(
            {
                "sma": sma,
                "ecc": ecc,
                "inc": inc,
                "num_sats": int(num_sats),
                "num_planes": int(num_planes),
                "aop": float(row[5] % 360.0),
            }
        )

    return samples


def _validate_metric_dict(metrics, sample_index):
    """Validate metric dictionary produced by metric_calculator."""
    if not isinstance(metrics, dict):
        raise TypeError(
            "Metrics for sample {} are not a dictionary.  Received type: {}".format(
                sample_index, type(metrics).__name__
            )
        )

    required = ["coverage_pct", "max_gap_min", "mean_revisit_min"]
    missing = [key for key in required if key not in metrics]
    if missing:
        raise KeyError(
            "Metrics for sample {} are missing required keys: {}".format(
                sample_index, ", ".join(missing)
            )
        )

    return {
        "coverage_pct": float(metrics["coverage_pct"]),
        "max_gap_min": float(metrics["max_gap_min"]),
        "mean_revisit_min": float(metrics["mean_revisit_min"]),
    }


def _get_orbitpy_version():
    """Try to detect OrbitPy version."""
    try:
        import orbitpy
        return getattr(orbitpy, "__version__", "unknown")
    except Exception:
        return "unknown"


def _save_metadata(output_csv, num_samples, num_successful, num_failed,
                   region_cfg, seed):
    """Save dataset metadata as a JSON file alongside the CSV."""
    metadata_path = os.path.splitext(output_csv)[0] + "_metadata.json"

    metadata = {
        "description": (
            "Phase 1 LEO coverage dataset for ML training.  "
            "Generated by the regional coverage pipeline using OrbitPy."
        ),
        "region": {
            "name": region_cfg.get("region_name", "Europe"),
            "lat_lower": region_cfg.get("lat_lower", 45.0),
            "lat_upper": region_cfg.get("lat_upper", 70.0),
            "lon_lower": region_cfg.get("lon_lower", -10.0),
            "lon_upper": region_cfg.get("lon_upper", 40.0),
        },
        "grid_resolution_deg": region_cfg.get("grid_resolution_deg", 2.0),
        "simulation_duration_days": region_cfg.get("simulation_duration_days", 1.0),
        "propagator": "J2 ANALYTICAL PROPAGATOR",
        "step_size_sec": 120.0,
        "sensor": {
            "type": "Basic Sensor",
            "fov_shape": "CIRCULAR",
            "fov_diameter_deg": 25.0,
        },
        "parameter_ranges": {
            "sma_km": list(PARAM_RANGES["sma_km"]),
            "ecc": list(PARAM_RANGES["ecc"]),
            "inc_deg": list(PARAM_RANGES["inc_deg"]),
            "num_sats": list(PARAM_RANGES["num_sats"]),
            "num_planes": list(PARAM_RANGES["num_planes"]),
            "aop_deg": list(PARAM_RANGES["aop_deg"]),
        },
        "lhs_seed": seed,
        "generation_date": datetime.date.today().isoformat(),
        "num_samples_requested": num_samples,
        "num_samples_successful": num_successful,
        "num_samples_failed": num_failed,
        "orbitpy_version": _get_orbitpy_version(),
        "output_columns": [
            "sma", "ecc", "inc", "num_sats", "num_planes", "aop",
            "perigee_alt_km", "apogee_alt_km",
            "coverage_pct", "max_gap_min", "mean_revisit_min",
        ],
    }

    with open(metadata_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    print("Metadata saved to: {}".format(metadata_path))
    return metadata_path


def generate_dataset(num_samples=10, output_csv="data/coverage_dataset.csv",
                     cleanup=True, seed=42):
    """Generate coverage dataset by running sampled constellation simulations.

    Parameters
    ----------
    num_samples : int
        Number of LHS samples to run.
    output_csv : str
        Path to the output CSV file.
    cleanup : bool
        If True, delete individual simulation output directories after
        metrics have been computed to save disk space.
    seed : int
        Random seed for reproducible Latin Hypercube sampling.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")

    normalized_output_csv = _normalize_path(output_csv)
    _ensure_parent_dir(normalized_output_csv)

    output_root = os.path.join(os.path.dirname(normalized_output_csv) or ".", "sim_outputs")
    os.makedirs(output_root, exist_ok=True)

    region_cfg = get_region_config()
    simulation_duration_days = float(region_cfg["simulation_duration_days"])

    samples = _generate_lhs_samples(num_samples=num_samples, seed=seed)

    rows = []
    failures = []

    print("=" * 60)
    print("Starting dataset generation for {} sample(s).".format(num_samples))
    print("Output CSV path: {}".format(normalized_output_csv))
    print("Simulation outputs root: {}".format(output_root))
    print("Simulation duration: {} day(s)".format(simulation_duration_days))
    print("Phase 1 LEO ranges: sma={}-{} km, ecc={}-{}, inc={}-{} deg".format(
        PARAM_RANGES["sma_km"][0], PARAM_RANGES["sma_km"][1],
        PARAM_RANGES["ecc"][0], PARAM_RANGES["ecc"][1],
        PARAM_RANGES["inc_deg"][0], PARAM_RANGES["inc_deg"][1],
    ))
    print("=" * 60)

    for sample_index, sample in enumerate(samples, start=1):
        sample_output_dir = os.path.join(output_root, "sample_{:04d}".format(sample_index))

        try:
            # Compute physical altitudes
            perigee_alt_km = sample["sma"] * (1.0 - sample["ecc"]) - EARTH_RADIUS_KM
            apogee_alt_km = sample["sma"] * (1.0 + sample["ecc"]) - EARTH_RADIUS_KM

            print("\n--- Sample {}/{} ---".format(sample_index, num_samples))
            print("  sma={:.1f}, ecc={:.4f}, inc={:.1f}, "
                  "num_sats={}, num_planes={}, aop={:.1f}".format(
                      sample["sma"], sample["ecc"], sample["inc"],
                      sample["num_sats"], sample["num_planes"], sample["aop"]))
            print("  perigee_alt={:.0f} km, apogee_alt={:.0f} km".format(
                perigee_alt_km, apogee_alt_km))

            satellites = build_constellation(
                sma=sample["sma"],
                ecc=sample["ecc"],
                inc=sample["inc"],
                num_sats=sample["num_sats"],
                num_planes=sample["num_planes"],
                aop=sample["aop"],
            )

            used_output_dir = run_simulation(
                satellites=satellites,
                region_config=region_cfg,
                output_dir=sample_output_dir,
            )

            if used_output_dir is None:
                raise RuntimeError(
                    "run_simulation returned None.  "
                    "Check orbitpy_runner logs above for details."
                )

            metrics = compute_metrics(
                output_dir=used_output_dir,
                simulation_duration_days=simulation_duration_days,
            )
            metrics = _validate_metric_dict(metrics, sample_index=sample_index)

            rows.append(
                {
                    "sma": sample["sma"],
                    "ecc": sample["ecc"],
                    "inc": sample["inc"],
                    "num_sats": sample["num_sats"],
                    "num_planes": sample["num_planes"],
                    "aop": sample["aop"],
                    "perigee_alt_km": round(perigee_alt_km, 3),
                    "apogee_alt_km": round(apogee_alt_km, 3),
                    "coverage_pct": metrics["coverage_pct"],
                    "max_gap_min": metrics["max_gap_min"],
                    "mean_revisit_min": metrics["mean_revisit_min"],
                }
            )

            print(
                "Sample {}/{} OK  (cov={:.2f}%, gap={:.1f}min, rev={:.1f}min)".format(
                    sample_index,
                    num_samples,
                    metrics["coverage_pct"],
                    metrics["max_gap_min"],
                    metrics["mean_revisit_min"],
                )
            )

            # Clean up to save disk space
            if cleanup and os.path.isdir(sample_output_dir):
                shutil.rmtree(sample_output_dir, ignore_errors=True)

        except Exception as exc:
            failures.append(
                {
                    "sample_index": sample_index,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "sma": sample["sma"],
                    "ecc": sample["ecc"],
                    "inc": sample["inc"],
                    "num_sats": sample["num_sats"],
                    "num_planes": sample["num_planes"],
                    "aop": sample["aop"],
                }
            )
            print("Sample {}/{} FAILED: {}".format(sample_index, num_samples, exc))
            continue

    columns = [
        "sma",
        "ecc",
        "inc",
        "num_sats",
        "num_planes",
        "aop",
        "perigee_alt_km",
        "apogee_alt_km",
        "coverage_pct",
        "max_gap_min",
        "mean_revisit_min",
    ]

    dataset_df = pd.DataFrame(rows, columns=columns)
    dataset_df.to_csv(normalized_output_csv, index=False)

    # Save metadata JSON
    _save_metadata(
        output_csv=normalized_output_csv,
        num_samples=num_samples,
        num_successful=len(dataset_df),
        num_failed=len(failures),
        region_cfg=region_cfg,
        seed=seed,
    )

    print("\n" + "=" * 60)
    print("Dataset generation finished.")
    print("Successful samples: {}".format(len(dataset_df)))
    print("Failed samples: {}".format(len(failures)))
    print("Dataset saved to: {}".format(normalized_output_csv))

    if len(dataset_df) > 0:
        print("\nSummary statistics:")
        print(dataset_df.describe(include="all").to_string())
    else:
        print("\nSummary statistics: no successful samples to summarize.")

    if failures:
        failures_csv = os.path.splitext(normalized_output_csv)[0] + "_failures.csv"
        pd.DataFrame(failures).to_csv(failures_csv, index=False)
        print("Failure log saved to: {}".format(failures_csv))

    return dataset_df


if __name__ == "__main__":
    generate_dataset(num_samples=10, output_csv="data/coverage_dataset.csv")
