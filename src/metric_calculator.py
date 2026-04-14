"""Compute coverage metrics from OrbitPy GRID COVERAGE access files."""

import csv
import glob
import os
import re


FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _normalize_path(path_value):
    """Return a clean absolute path.  Works on both Linux and Windows."""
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


def _normalize_header(text):
    """Normalize CSV header text for robust matching.

    Strips all non-alphanumeric characters and lowercases.
    Example: "GP index" -> "gpindex", "time index" -> "timeindex"
    """
    return "".join(ch for ch in str(text).strip().lower() if ch.isalnum())


def _find_access_files(output_dir):
    """Find access*.csv files recursively under output_dir."""
    pattern = os.path.join(output_dir, "**", "access*.csv")
    files = glob.glob(pattern, recursive=True)
    return sorted(path for path in files if os.path.isfile(path))


def _find_grid_files(output_dir):
    """Find grid point files in the output directory.

    OrbitPy writes grid files as ``grid0``, ``grid1``, etc. directly
    inside the main output directory.  They are CSV files but may or
    may not have a .csv extension.
    """
    candidates = []
    if output_dir and os.path.isdir(output_dir):
        # Match both "grid0" (no extension) and "grid0.csv"
        for name in os.listdir(output_dir):
            if name.lower().startswith("grid") and os.path.isfile(os.path.join(output_dir, name)):
                candidates.append(os.path.join(output_dir, name))

    return sorted(candidates)


def _extract_first_float(text, field_name, file_path):
    """Extract first floating-point value from a metadata line."""
    match = FLOAT_PATTERN.search(str(text))
    if not match:
        raise ValueError(
            "Could not parse {} from metadata line '{}' in {}".format(
                field_name, str(text).strip(), file_path
            )
        )
    return float(match.group(0))


def _read_grid_point_count(grid_file):
    """Count grid points from a grid CSV file.

    The file has one header row (``lat [deg],lon [deg]``) followed by
    one row per grid point.
    """
    count = 0
    try:
        with open(grid_file, "r", newline="", encoding="utf-8") as fp:
            reader = csv.reader(fp)
            header = next(reader, None)
            if header is None:
                return 0
            for row in reader:
                if row and any(str(cell).strip() for cell in row):
                    count += 1
    except Exception as exc:
        print("[metric_calculator] WARNING: Cannot read grid file {}: {}".format(grid_file, exc))
        return 0
    return count


def print_access_file_sample(output_dir, num_lines=10):
    """Print the first lines of one access file so format can be verified."""
    normalized_output_dir = _normalize_path(output_dir)
    access_files = _find_access_files(normalized_output_dir)
    if not access_files:
        print("[metric_calculator] No access*.csv files found in {}".format(normalized_output_dir))
        return None

    sample_file = access_files[0]
    print("\nSample access file: {}".format(sample_file))
    print("--- first {} lines ---".format(num_lines))

    with open(sample_file, "r", encoding="utf-8", errors="replace") as fp:
        for line_index, line in enumerate(fp):
            if line_index >= num_lines:
                break
            print(line.rstrip("\n"))

    print("--- end of sample ---\n")
    return sample_file


def _read_grid_access_file(file_path):
    """Read one OrbitPy GRID COVERAGE access file.

    OrbitPy grid coverage CSV format (documented at
    orbitpy.readthedocs.io/en/latest/module_coveragecalculator.html):

        Row 1: coverage type label, e.g. "GRID COVERAGE"
        Row 2: epoch in Julian Day UT1, e.g. "Epoch [JDUT1] is 2458265.0"
        Row 3: step size in seconds, e.g. "Step size [s] is 2.0"
        Row 4: duration in days, e.g. "Mission Duration [Days] is 0.1"
        Row 5: CSV header row, e.g. "time index,GP index,lat [deg],lon [deg]"
        Row 6+: data rows
    """
    with open(file_path, "r", newline="", encoding="utf-8", errors="replace") as fp:
        lines = fp.readlines()

    if len(lines) < 5:
        raise ValueError(
            "Access file {} has fewer than 5 lines — not a valid OrbitPy access file.".format(
                file_path
            )
        )

    coverage_type = lines[0].strip()
    if "GRID COVERAGE" not in coverage_type.upper():
        raise ValueError(
            "Access file {} is not GRID COVERAGE.  Found header: '{}'".format(
                file_path, coverage_type
            )
        )

    epoch_jdut1 = _extract_first_float(lines[1], "epoch", file_path)
    step_size_sec = _extract_first_float(lines[2], "step size", file_path)
    duration_days = _extract_first_float(lines[3], "duration", file_path)

    # Row 5 onwards is headed CSV data
    reader = csv.DictReader(lines[4:])
    if not reader.fieldnames:
        return {
            "epoch_jdut1": epoch_jdut1,
            "step_size_sec": step_size_sec,
            "duration_days": duration_days,
            "access_pairs": [],
        }

    normalized_headers = {_normalize_header(name): name for name in reader.fieldnames}

    # OrbitPy columns: "time index", "GP index", "lat [deg]", "lon [deg]"
    time_col = normalized_headers.get("timeindex")
    gp_col = normalized_headers.get("gpindex")

    if time_col is None or gp_col is None:
        raise ValueError(
            "Access file {} does not contain required 'time index' and 'GP index' columns.  "
            "Detected columns: {}".format(file_path, reader.fieldnames)
        )

    access_pairs = []
    for row in reader:
        try:
            time_text = str(row.get(time_col, "")).strip()
            gp_text = str(row.get(gp_col, "")).strip()
            if not time_text or not gp_text:
                continue

            time_index = int(float(time_text))
            gp_index = int(float(gp_text))
            if time_index < 0 or gp_index < 0:
                continue
            access_pairs.append((gp_index, time_index))
        except Exception:
            continue

    return {
        "epoch_jdut1": epoch_jdut1,
        "step_size_sec": step_size_sec,
        "duration_days": duration_days,
        "access_pairs": access_pairs,
    }


def _build_access_intervals(time_indices, step_size_sec, total_duration_sec):
    """Convert discrete access time indices to continuous access intervals in seconds."""
    if not time_indices:
        return []

    sorted_idx = sorted(set(int(value) for value in time_indices if int(value) >= 0))
    if not sorted_idx:
        return []

    intervals = []
    run_start = sorted_idx[0]
    run_end = sorted_idx[0]

    for current_idx in sorted_idx[1:]:
        if current_idx <= run_end + 1:
            run_end = current_idx
            continue

        intervals.append((run_start * step_size_sec, (run_end + 1) * step_size_sec))
        run_start = current_idx
        run_end = current_idx

    intervals.append((run_start * step_size_sec, (run_end + 1) * step_size_sec))

    clipped = []
    for start_sec, end_sec in intervals:
        start_sec = max(0.0, min(total_duration_sec, float(start_sec)))
        end_sec = max(0.0, min(total_duration_sec, float(end_sec)))
        if end_sec > start_sec:
            clipped.append((start_sec, end_sec))

    return clipped


def _compute_gap_seconds(access_intervals, total_duration_sec):
    """Compute uncovered gaps in seconds for one grid point."""
    if total_duration_sec <= 0:
        return [0.0]

    if not access_intervals:
        return [float(total_duration_sec)]

    gaps = []
    cursor = 0.0
    for start_sec, end_sec in access_intervals:
        if start_sec > cursor:
            gaps.append(start_sec - cursor)
        cursor = max(cursor, end_sec)

    if cursor < total_duration_sec:
        gaps.append(total_duration_sec - cursor)

    if not gaps:
        gaps.append(0.0)

    return gaps


def _infer_total_grid_points(output_dir, max_observed_gp_index):
    """Infer total grid points from grid files, fallback to max GP index + 1."""
    grid_files = _find_grid_files(output_dir)
    for grid_file in grid_files:
        try:
            count = _read_grid_point_count(grid_file)
            if count > 0:
                print("[metric_calculator] Found {} grid points in {}".format(count, grid_file))
                return count
        except Exception as exc:
            print("[metric_calculator] Could not parse grid file {}: {}".format(grid_file, exc))

    if max_observed_gp_index is not None and max_observed_gp_index >= 0:
        inferred = int(max_observed_gp_index) + 1
        print(
            "[metric_calculator] No grid file found.  "
            "Inferring {} grid points from max GP index.".format(inferred)
        )
        return inferred
    return 0


def compute_metrics(output_dir, simulation_duration_days):
    """Compute coverage and revisit metrics from OrbitPy GRID COVERAGE access files.

    Returns
    -------
    dict
        {"coverage_pct": float, "max_gap_min": float, "mean_revisit_min": float}
    """
    zero_result = {"coverage_pct": 0.0, "max_gap_min": 0.0, "mean_revisit_min": 0.0}

    try:
        normalized_output_dir = _normalize_path(output_dir)
    except Exception as exc:
        print("[metric_calculator] Invalid output_dir '{}': {}".format(output_dir, exc))
        return zero_result

    access_files = _find_access_files(normalized_output_dir)
    if not access_files:
        print("[metric_calculator] No access*.csv files found in {}".format(normalized_output_dir))
        return zero_result

    print("[metric_calculator] Found {} access file(s).".format(len(access_files)))

    gp_to_times = {}
    step_sizes_sec = []
    durations_days = [float(simulation_duration_days)]

    for file_path in access_files:
        try:
            parsed = _read_grid_access_file(file_path)
        except Exception as exc:
            print("[metric_calculator] Skipping access file {}: {}".format(file_path, exc))
            continue

        if parsed["step_size_sec"] > 0:
            step_sizes_sec.append(float(parsed["step_size_sec"]))
        if parsed["duration_days"] > 0:
            durations_days.append(float(parsed["duration_days"]))

        for gp_index, time_index in parsed["access_pairs"]:
            gp_to_times.setdefault(gp_index, set()).add(time_index)

    if not gp_to_times:
        print("[metric_calculator] Access files were found but no parseable GRID COVERAGE rows.")
        return zero_result

    step_size_sec = min(step_sizes_sec) if step_sizes_sec else 60.0
    duration_days = max(durations_days) if durations_days else float(simulation_duration_days)
    total_duration_sec = max(0.0, duration_days * 24.0 * 3600.0)

    max_observed_gp_index = max(gp_to_times.keys()) if gp_to_times else None
    total_grid_points = _infer_total_grid_points(normalized_output_dir, max_observed_gp_index)
    if total_grid_points <= 0:
        total_grid_points = len(gp_to_times)

    covered_points = sum(1 for values in gp_to_times.values() if values)
    coverage_pct = 0.0
    if total_grid_points > 0:
        coverage_pct = 100.0 * float(covered_points) / float(total_grid_points)

    all_gap_seconds = []
    for gp_index in range(total_grid_points):
        intervals = _build_access_intervals(
            time_indices=gp_to_times.get(gp_index, set()),
            step_size_sec=step_size_sec,
            total_duration_sec=total_duration_sec,
        )
        all_gap_seconds.extend(_compute_gap_seconds(intervals, total_duration_sec))

    max_gap_min = (max(all_gap_seconds) / 60.0) if all_gap_seconds else 0.0
    mean_revisit_min = (
        (sum(all_gap_seconds) / len(all_gap_seconds) / 60.0) if all_gap_seconds else 0.0
    )

    print(
        "[metric_calculator] Metrics: coverage={:.2f}%, max_gap={:.2f} min, "
        "mean_revisit={:.2f} min  (grid_pts={}, covered={})".format(
            coverage_pct, max_gap_min, mean_revisit_min,
            total_grid_points, covered_points,
        )
    )

    return {
        "coverage_pct": float(coverage_pct),
        "max_gap_min": float(max_gap_min),
        "mean_revisit_min": float(mean_revisit_min),
    }


if __name__ == "__main__":
    previous_output_dir = os.path.join("data", "sim_output")

    print_access_file_sample(previous_output_dir, num_lines=10)
    metrics = compute_metrics(previous_output_dir, simulation_duration_days=1.0)

    print("coverage_pct:", metrics["coverage_pct"])
    print("max_gap_min:", metrics["max_gap_min"])
    print("mean_revisit_min:", metrics["mean_revisit_min"])
