"""Run OrbitPy simulations for a satellite constellation and region."""

import glob
import importlib
import os
import traceback


def _normalize_path(path_value):
    """Return a clean absolute path.  Works on both Linux and Windows."""
    if path_value is None:
        raise ValueError("Path cannot be None.")

    path_text = str(path_value).strip()
    if not path_text:
        raise ValueError("Path cannot be empty.")

    # WSL-on-Windows translation (only when actually running on Windows)
    if os.name == "nt":
        lowered = path_text.lower()
        if (lowered.startswith("/mnt/") and len(path_text) > 7
                and path_text[5].isalpha() and path_text[6] == "/"):
            drive_letter = path_text[5].upper()
            suffix = path_text[7:]
            path_text = "{}:/{}".format(drive_letter, suffix)

    return os.path.abspath(os.path.normpath(path_text))


def _import_mission_class():
    """Import OrbitPy Mission class with a clear actionable error."""
    try:
        mission_module = importlib.import_module("orbitpy.mission")
        return mission_module.Mission
    except Exception as exc:
        raise RuntimeError(
            "Could not import orbitpy.mission.Mission. "
            "Install the EarthObservationSimulator OrbitPy stack "
            "(python 3.8, instrupy, propcov, orbitpy) and verify the import works. "
            "Original error: {}".format(exc)
        ) from exc


def _validate_region_config(region_config):
    """Validate and normalize required region settings."""
    if not isinstance(region_config, dict):
        raise ValueError("region_config must be a dictionary.")

    required = [
        "lat_lower",
        "lat_upper",
        "lon_lower",
        "lon_upper",
        "grid_resolution_deg",
        "simulation_duration_days",
    ]
    missing = [key for key in required if key not in region_config]
    if missing:
        raise ValueError(
            "region_config is missing required keys: {}".format(", ".join(missing))
        )

    epoch_cfg = dict(region_config.get("epoch", {}))
    if not epoch_cfg:
        epoch_cfg = {
            "year": 2024,
            "month": 1,
            "day": 1,
            "hour": 0,
            "minute": 0,
            "second": 0,
        }

    epoch_cfg["@type"] = "GREGORIAN_UT1"
    epoch_cfg.pop("utc", None)  # not an OrbitPy field

    return {
        "epoch": epoch_cfg,
        "duration_days": float(region_config["simulation_duration_days"]),
        "min_elevation_deg": float(region_config.get("min_elevation_deg", 5.0)),
        "grid": {
            # CRITICAL: OrbitPy expects "autoGrid" (camelCase), not "autogrid"
            "@type": "autoGrid",
            "@id": 1,
            "latUpper": float(region_config["lat_upper"]),
            "latLower": float(region_config["lat_lower"]),
            "lonUpper": float(region_config["lon_upper"]),
            "lonLower": float(region_config["lon_lower"]),
            "gridRes": float(region_config["grid_resolution_deg"]),
        },
    }


def _default_instrument_for_coverage(sat_index):
    """Create a basic sensor so OrbitPy can generate GRID COVERAGE output.

    OrbitPy / InstruPy require at minimum:
      - @type, fieldOfViewGeometry, orientation
    The orientation block is mandatory even for a nadir-aligned sensor.
    """
    return {
        "@type": "Basic Sensor",
        "@id": "sensor_{}".format(sat_index),
        "name": "sensor_{}".format(sat_index),
        "fieldOfViewGeometry": {
            "shape": "CIRCULAR",
            "diameter": 25.0,
        },
        "orientation": {
            "referenceFrame": "SC_BODY_FIXED",
            "convention": "REF_FRAME_ALIGNED",
        },
    }


def _extract_orbit_state(sat, sat_index):
    """Support both {'date','state'} and {'orbitState':{...}} satellite formats."""
    if not isinstance(sat, dict):
        raise ValueError("satellites[{}] must be a dictionary.".format(sat_index))

    if "orbitState" in sat:
        orbit_state = dict(sat["orbitState"])
    elif "date" in sat and "state" in sat:
        orbit_state = {
            "date": dict(sat["date"]),
            "state": dict(sat["state"]),
        }
    else:
        raise ValueError(
            "satellites[{}] must contain either 'orbitState' or 'date'+'state' entries.".format(
                sat_index
            )
        )

    if "date" not in orbit_state or "state" not in orbit_state:
        raise ValueError(
            "satellites[{}] orbit state is missing date/state.".format(sat_index)
        )

    orbit_state["date"] = dict(orbit_state["date"])
    orbit_state["state"] = dict(orbit_state["state"])

    orbit_state["date"].setdefault("@type", "GREGORIAN_UT1")
    orbit_state["state"].setdefault("@type", "KEPLERIAN_EARTH_CENTERED_INERTIAL")

    return orbit_state


def _build_spacecraft_entries(satellites, min_elevation_deg):
    """Build OrbitPy spacecraft entries from the provided satellite list."""
    if not isinstance(satellites, list) or not satellites:
        raise ValueError("satellites must be a non-empty list.")

    entries = []
    for sat_index, sat in enumerate(satellites):
        orbit_state = _extract_orbit_state(sat, sat_index)

        instrument_entry = sat.get("instrument")
        if instrument_entry is None:
            instrument_entry = _default_instrument_for_coverage(sat_index)

        spacecraft_bus = sat.get("spacecraftBus")
        if spacecraft_bus is None:
            spacecraft_bus = {
                "name": "bus_{}".format(sat_index),
                "orientation": {
                    "referenceFrame": "NADIR_POINTING",
                    "convention": "REF_FRAME_ALIGNED",
                },
            }

        entries.append(
            {
                "@id": sat.get("@id", "sat_{}".format(sat_index)),
                "name": sat.get("name", "sat_{}".format(sat_index)),
                "spacecraftBus": spacecraft_bus,
                "instrument": instrument_entry,
                "orbitState": orbit_state,
            }
        )

    return entries


def _find_access_files(output_dir):
    """Find OrbitPy-generated access files under output_dir."""
    pattern = os.path.join(output_dir, "**", "access*.csv")
    files = glob.glob(pattern, recursive=True)
    return sorted(path for path in files if os.path.isfile(path))


def run_simulation(satellites, region_config, output_dir="data/sim_output"):
    """Run a GRID COVERAGE simulation in OrbitPy.

    Parameters
    ----------
    satellites : list
        List of satellite dictionaries from constellation_builder.py.
    region_config : dict
        Region configuration dictionary from region_config.py.
    output_dir : str
        Output directory for simulation results.

    Returns
    -------
    str or None
        Absolute path to the output directory on success, None on failure.
    """
    try:
        Mission = _import_mission_class()
    except Exception as exc:
        print("[orbitpy_runner] FATAL: {}".format(exc))
        return None

    try:
        normalized_region = _validate_region_config(region_config)
        spacecraft_entries = _build_spacecraft_entries(
            satellites=satellites,
            min_elevation_deg=normalized_region["min_elevation_deg"],
        )

        normalized_output_dir = _normalize_path(output_dir)
        os.makedirs(normalized_output_dir, exist_ok=True)

        # OrbitPy expects outDir with a trailing separator so it can join
        # sub-paths correctly.  Use forward slashes (works on all OS).
        out_dir_for_orbitpy = normalized_output_dir.replace("\\", "/")
        if not out_dir_for_orbitpy.endswith("/"):
            out_dir_for_orbitpy += "/"

        mission_dict = {
            "epoch": normalized_region["epoch"],
            "duration": normalized_region["duration_days"],
            "spacecraft": spacecraft_entries,
            "grid": [normalized_region["grid"]],
            "propagator": {
                "@type": "J2 ANALYTICAL PROPAGATOR",
                "stepSize": 120.0,
            },
            "settings": {
                "outDir": out_dir_for_orbitpy,
                "coverageType": "GRID COVERAGE",
            },
        }

        print("[orbitpy_runner] Constructing mission from dict ...")
        print("[orbitpy_runner]   epoch        = {}".format(mission_dict["epoch"]))
        print("[orbitpy_runner]   duration     = {} days".format(mission_dict["duration"]))
        print("[orbitpy_runner]   spacecraft   = {} satellite(s)".format(len(spacecraft_entries)))
        print("[orbitpy_runner]   grid         = {}".format(mission_dict["grid"]))
        print("[orbitpy_runner]   outDir       = {}".format(out_dir_for_orbitpy))

        mission = Mission.from_dict(mission_dict)
        print("[orbitpy_runner] Mission object created.  Executing ...")
        output_info = mission.execute()
        print("[orbitpy_runner] Mission.execute() returned {} output-info object(s).".format(
            0 if output_info is None else len(output_info)
        ))

        access_files = _find_access_files(normalized_output_dir)

        if not access_files:
            print(
                "[orbitpy_runner] WARNING: Mission executed but no access files were produced in {}.".format(
                    normalized_output_dir
                )
            )
            print(
                "[orbitpy_runner]   This usually means coverage was not computed.\n"
                "[orbitpy_runner]   Check that the instrument has a valid fieldOfViewGeometry and orientation."
            )
            # List what WAS generated so the user can debug
            for root, dirs, files in os.walk(normalized_output_dir):
                for f in files:
                    print("[orbitpy_runner]   generated: {}".format(os.path.join(root, f)))
            return None

        print(
            "[orbitpy_runner] Mission completed successfully.  "
            "Generated {} access file(s) under {}.".format(
                len(access_files), normalized_output_dir
            )
        )
        return normalized_output_dir

    except Exception as exc:
        print("[orbitpy_runner] Simulation failed: {}".format(exc))
        print("[orbitpy_runner] Traceback:\n{}".format(traceback.format_exc()))
        return None


if __name__ == "__main__":
    try:
        from .region_config import get_region_config
        from .constellation_builder import build_constellation
    except ImportError:
        from region_config import get_region_config
        from constellation_builder import build_constellation

    cfg = get_region_config()
    sats = build_constellation(
        sma=7078,
        ecc=0.001,
        inc=53.0,
        num_sats=6,
        num_planes=3,
        aop=0,
    )

    used_output_dir = run_simulation(sats, cfg)
    if used_output_dir is not None:
        print("Simulation complete.")
        print(used_output_dir)
    else:
        print("Simulation failed.")
