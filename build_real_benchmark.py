# labels the 9 real constellations on the same european grid and settings as the synthetic data
# input: 9_satellite.csv from download_tles.py, output: coverage_benchmark.csv
import time
import numpy as np
import pandas as pd
from skyfield.api import load, EarthSatellite
from skyfield.framelib import itrs

INPUT_CSV = "9_satellite.csv"
OUTPUT_CSV = "coverage_benchmark.csv"

# europe 35-72 N, 10 W - 40 E at 1 deg = 1938 cells
LAT_MIN, LAT_MAX = 35.0, 72.0
LON_MIN, LON_MAX = -10.0, 40.0
GRID_STEP = 1.0

START_UTC = (2026, 5, 25, 0, 0, 0)
N_DAYS = 30
STEP_MIN = 2

ELEV_MASK_DEG = 10.0
C_KM_S = 299792.458

# constellation info copied into every row
META_COLS = ["orbit_regime", "operator", "country", "mission_purpose",
             "frequency_user", "design_altitude_km", "design_inclination_deg",
             "walker_designation"]


def build_grid():
    lats = np.arange(LAT_MIN, LAT_MAX + GRID_STEP, GRID_STEP)
    lons = np.arange(LON_MIN, LON_MAX + GRID_STEP, GRID_STEP)
    return [(la, lo) for la in lats for lo in lons]


def observer_enu(lat_deg, lon_deg):
    # observer position (km) and local east/north/up vectors on wgs84
    R = 6378.137
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    N = R / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    obs = np.array([N * np.cos(lat) * np.cos(lon),
                    N * np.cos(lat) * np.sin(lon),
                    N * (1 - e2) * np.sin(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    return obs, east, north, up


def gap_stats(covered, step_min):
    # mean and max gap in minutes, gaps at the start and end of the window count too
    gaps = []
    cur = 0
    for c in covered:
        if not c:
            cur += 1
        elif cur > 0:
            gaps.append(cur)
            cur = 0
    if cur > 0:
        gaps.append(cur)
    if not gaps:
        return 0.0, 0.0
    g = np.array(gaps) * step_min
    return float(g.mean()), float(g.max())


def main():
    ts = load.timescale()
    sats_df = pd.read_csv(INPUT_CSV)

    n_steps = int(N_DAYS * 24 * 60 / STEP_MIN)
    minutes = np.arange(n_steps) * STEP_MIN
    t = ts.utc(START_UTC[0], START_UTC[1], START_UTC[2], START_UTC[3], minutes)
    print(f"grid {GRID_STEP} deg | {N_DAYS} days | {STEP_MIN} min steps | "
          f"{n_steps} steps | mask {ELEV_MASK_DEG} deg")

    # per constellation: mean altitude, mean inclination, satellite count and metadata
    agg = {
        "mean_altitude_km": ("estimated_altitude_km", "mean"),
        "mean_inclination_deg": ("inclination_deg", "mean"),
        "n_satellites": ("norad_id", "count"),
    }
    for m in META_COLS:
        agg[m] = (m, "first")
    const_info = sats_df.groupby("constellation").agg(**agg)
    const_info["mean_altitude_km"] = const_info["mean_altitude_km"].round(2)
    const_info["mean_inclination_deg"] = const_info["mean_inclination_deg"].round(2)

    print("propagating satellites ...")
    t0 = time.time()
    sat_ecef = {}
    for cname, grp in sats_df.groupby("constellation"):
        arrs = [EarthSatellite(r["tle_line1"], r["tle_line2"], r["satellite_name"], ts)
                .at(t).frame_xyz(itrs).km.T for _, r in grp.iterrows()]
        sat_ecef[cname] = np.array(arrs, dtype=np.float32)   # float32 to save memory
    print(f"  done in {time.time() - t0:.1f}s")

    print("computing labels ...")
    t0 = time.time()
    cells = build_grid()
    records = []
    for i, (lat, lon) in enumerate(cells):
        obs, east, north, up = observer_enu(lat, lon)
        obs, east = obs.astype(np.float32), east.astype(np.float32)
        north, up = north.astype(np.float32), up.astype(np.float32)
        for cname, ecef in sat_ecef.items():
            d = ecef - obs
            u = d @ up
            horiz = np.sqrt((d @ east) ** 2 + (d @ north) ** 2)
            elev = np.degrees(np.arctan2(u, horiz))
            visible = elev > ELEV_MASK_DEG
            n_vis = visible.sum(axis=0)
            covered = n_vis >= 1

            coverage_pct = 100.0 * covered.mean()
            access_count = int(np.sum(covered[1:] & ~covered[:-1]) + (1 if covered[0] else 0))
            mean_gap, max_gap = gap_stats(covered, STEP_MIN)
            # round trip time to the nearest visible satellite
            slant = np.sqrt((d ** 2).sum(axis=2))
            nearest = np.where(visible, slant, np.inf).min(axis=0)
            lat_ms = np.where(covered, 2 * nearest / C_KM_S * 1000.0, np.nan)
            mean_latency = float(np.nanmean(lat_ms)) if covered.any() else None

            ci = const_info.loc[cname]
            records.append({
                "latitude": lat, "longitude": lon,
                "constellation": cname,
                "orbit_regime": ci["orbit_regime"],
                "operator": ci["operator"],
                "country": ci["country"],
                "mission_purpose": ci["mission_purpose"],
                "frequency_user": ci["frequency_user"],
                "design_altitude_km": ci["design_altitude_km"],
                "design_inclination_deg": ci["design_inclination_deg"],
                "walker_designation": ci["walker_designation"],
                "mean_altitude_km": ci["mean_altitude_km"],
                "mean_inclination_deg": ci["mean_inclination_deg"],
                "n_satellites": int(ci["n_satellites"]),
                "elevation_mask_deg": ELEV_MASK_DEG,
                "time_window_days": N_DAYS,
                "timestep_min": STEP_MIN,
                "coverage_pct": round(coverage_pct, 2),
                "access_count": access_count,
                "mean_gap_min": round(mean_gap, 2),
                "max_gap_min": round(max_gap, 2),
                "n_vis_mean": round(float(n_vis.mean()), 2),
                "mean_latency_ms": round(mean_latency, 2) if mean_latency is not None else None,
            })
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(cells)} cells ({time.time() - t0:.0f}s)")
    print(f"  done in {time.time() - t0:.1f}s")

    bench = pd.DataFrame(records)
    bench.to_csv(OUTPUT_CSV, index=False)
    print(f"\nsaved {len(bench)} rows x {len(bench.columns)} columns to {OUTPUT_CSV}")
    print("\nmean coverage by constellation:")
    print(bench.groupby("constellation")["coverage_pct"].mean().round(1).to_string())


if __name__ == "__main__":
    main()
