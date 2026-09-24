# generates the synthetic per-cell training dataset (one row per design and grid cell)
import os
import time
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from sgp4.api import Satrec, SatrecArray, WGS72, jday
from skyfield.api import load
from skyfield.sgp4lib import TEME_to_ITRF

MU = 398600.4418
AE = 6378.137
F_WGS84 = 1 / 298.257223563
E2 = F_WGS84 * (2 - F_WGS84)

# simulation settings
REGION = dict(lat_min=35.0, lat_max=72.0, lon_min=-10.0, lon_max=40.0)
GRID_RES_DEG = 1.0
ELEV_MASK_DEG = 10.0
WINDOW_DAYS = 30
TIMESTEP_S = 120           # 2 min step, see timestep_sensitivity.py
EPOCH = (2026, 5, 20, 0, 0, 0)
RNG_SEED = 42
WALKER_MAX_SATS = 60

# chunk sizes for the elevation pass, lower them if memory is tight
SAT_CHUNK = 8
TIME_CHUNK = 1000

BATCH = dict(walker=150, rgt=130, molniya=110, lfc=110)


def lhs_scaled(n, ranges, seed):
    # latin hypercube sample scaled to the given ranges
    unit = LatinHypercube(d=len(ranges), seed=seed).random(n)
    out = np.empty_like(unit)
    for j, (lo, hi) in enumerate(ranges):
        out[:, j] = lo + unit[:, j] * (hi - lo)
    return out


def mean_motion_rad_min(a_km):
    return np.sqrt(MU / a_km ** 3) * 60.0


def a_from_revs_per_day(revs_per_day):
    n_rad_s = revs_per_day * 2 * np.pi / 86400.0
    return (MU / n_rad_s ** 2) ** (1 / 3)


# each sampler returns designs with a "sats" list of (a, ecc, inc, raan, argp, M)
def sample_walker(n, seed):
    ranges = [(400.0, 1500.0), (40.0, 100.0), (10, WALKER_MAX_SATS), (1, 20)]
    designs = []
    for alt, inc, tot, planes in lhs_scaled(n, ranges, seed):
        planes, tot = int(round(planes)), int(round(tot))
        if planes < 1:
            continue
        spp = tot // planes
        if spp < 1:
            continue
        tot = spp * planes
        F = int(np.random.default_rng(int(alt)).integers(0, planes))
        a = AE + alt
        sats = []
        for p in range(planes):
            raan = p * 360.0 / planes
            for k in range(spp):
                M = (k * 360.0 / spp + p * F * 360.0 / tot) % 360.0
                sats.append((a, 0.0, inc, raan, 0.0, M))
        designs.append(dict(family="walker", altitude_km=alt, inclination_deg=inc,
                            total_sats=tot, planes=planes, phasing_F=F, sats=sats))
    return designs


def sample_rgt(n, seed):
    repeat_options = [(14, 1), (15, 1), (29, 2), (43, 3)]
    ranges = [(0, len(repeat_options) - 1e-6), (40.0, 100.0),
              (0.0, 360.0), (6, 24)]
    designs = []
    for ridx, inc, raan, nsat in lhs_scaled(n, ranges, seed):
        revs, days = repeat_options[int(ridx)]
        nsat = int(round(nsat))
        if nsat < 1:
            continue
        a = a_from_revs_per_day(revs / days)
        if a - AE < 350:
            continue
        sats = [(a, 0.0, inc, raan, 0.0, (k * 360.0 / nsat) % 360.0)
                for k in range(nsat)]
        designs.append(dict(family="rgt", repeat_revs=revs, repeat_days=days,
                            inclination_deg=inc, raan_deg=raan, total_sats=nsat,
                            sats=sats))
    return designs


def sample_molniya(n, seed):
    a = a_from_revs_per_day(2.0)          # 12 h period
    ranges = [(0.60, 0.74), (0.0, 360.0), (2, 12)]
    inc, argp = 63.4, 270.0
    designs = []
    for ecc, raan, nsat in lhs_scaled(n, ranges, seed):
        nsat = int(round(nsat))
        if nsat < 1:
            continue
        if a * (1 - ecc) - AE < 350:
            continue
        sats = [(a, ecc, inc, raan, argp, (k * 360.0 / nsat) % 360.0)
                for k in range(nsat)]
        designs.append(dict(family="molniya", eccentricity=ecc, inclination_deg=inc,
                            argp_deg=argp, raan_deg=raan, total_sats=nsat,
                            perigee_alt_km=a * (1 - ecc) - AE, sats=sats))
    return designs


def sample_lfc(n, seed):
    ranges = [(2, 8), (2, 8), (400.0, 1500.0), (40.0, 100.0)]
    designs = []
    for No, Nso, alt, inc in lhs_scaled(n, ranges, seed):
        No, Nso = int(round(No)), int(round(Nso))
        if No < 1 or Nso < 1:
            continue
        Nc = int(np.random.default_rng(int(alt)).integers(0, No))
        a = AE + alt
        sats = []
        for i in range(No):
            raan = 360.0 * i / No
            for j in range(Nso):
                M = (360.0 * j / Nso + 360.0 * Nc * i / (No * Nso)) % 360.0
                sats.append((a, 0.0, inc, raan, 0.0, M))
        designs.append(dict(family="lfc", planes_No=No, sats_per_plane_Nso=Nso,
                            phasing_Nc=Nc, altitude_km=alt, inclination_deg=inc,
                            total_sats=No * Nso, sats=sats))
    return designs


SAMPLERS = dict(walker=sample_walker, rgt=sample_rgt,
                molniya=sample_molniya, lfc=sample_lfc)

# same columns for every family so all rows fit one csv
ALL_COLUMNS = [
    "design_id", "family", "total_sats", "inclination_deg",
    "altitude_km", "planes", "phasing_F",
    "repeat_revs", "repeat_days", "raan_deg",
    "eccentricity", "argp_deg", "perigee_alt_km",
    "planes_No", "sats_per_plane_Nso", "phasing_Nc",
    "cell_lat_deg", "cell_lon_deg",
    "coverage_pct", "mean_gap_min", "max_gap_min",
]


def build_grid():
    # observer positions and local up vectors for every grid cell
    lats = np.arange(REGION["lat_min"], REGION["lat_max"] + 1e-9, GRID_RES_DEG)
    lons = np.arange(REGION["lon_min"], REGION["lon_max"] + 1e-9, GRID_RES_DEG)
    LON, LAT = np.meshgrid(lons, lats)
    lat_flat = LAT.ravel()
    lon_flat = LON.ravel()
    phi = np.radians(lat_flat)
    lam = np.radians(lon_flat)
    N = AE / np.sqrt(1 - E2 * np.sin(phi) ** 2)
    obs = np.stack([N * np.cos(phi) * np.cos(lam),
                    N * np.cos(phi) * np.sin(lam),
                    N * (1 - E2) * np.sin(phi)], axis=0)
    up = np.stack([np.cos(phi) * np.cos(lam),
                   np.cos(phi) * np.sin(lam),
                   np.sin(phi)], axis=0)
    return obs, up, len(phi), lat_flat, lon_flat


def make_satrec(a, ecc, inc, raan, argp, M, epoch_days):
    s = Satrec()
    s.sgp4init(WGS72, 'i', 1, epoch_days, 0.0, 0.0, 0.0,
               ecc, np.radians(argp), np.radians(inc),
               np.radians(M), mean_motion_rad_min(a), np.radians(raan))
    return s


def propagate_ecef(design, jds, frs, jd_ut1, epoch_days):
    # batched sgp4 for all satellites, then teme -> earth fixed (nsat, 3, ntime)
    recs = [make_satrec(*el, epoch_days) for el in design["sats"]]
    e, rT, vT = SatrecArray(recs).sgp4(jds, frs)
    nsat, ntime, _ = rT.shape
    rTEME = rT.transpose(2, 0, 1).reshape(3, nsat * ntime)
    vTEME = vT.transpose(2, 0, 1).reshape(3, nsat * ntime)
    jd_tiled = np.tile(jd_ut1, nsat)
    rI, _ = TEME_to_ITRF(jd_tiled, rTEME, vTEME)
    return rI.reshape(3, nsat, ntime).transpose(1, 0, 2)


def _compute_visible(design, jds, frs, jd_ut1, epoch_days, obs, up, n_grid):
    # true where at least one satellite is above the elevation mask
    sat_ecef = propagate_ecef(design, jds, frs, jd_ut1, epoch_days)
    nsat, _, ntime = sat_ecef.shape
    sin_mask = np.sin(np.radians(ELEV_MASK_DEG))
    visible = np.zeros((n_grid, ntime), dtype=bool)
    for s0 in range(0, nsat, SAT_CHUNK):
        s1 = min(s0 + SAT_CHUNK, nsat)
        sc = sat_ecef[s0:s1]
        for t0 in range(0, ntime, TIME_CHUNK):
            t1 = min(t0 + TIME_CHUNK, ntime)
            los = sc[:, :, None, t0:t1] - obs[None, :, :, None]
            proj = (up[None, :, :, None] * los).sum(1)
            rng = np.sqrt((los ** 2).sum(1))
            vis = (proj / rng) >= sin_mask
            visible[:, t0:t1] |= vis.any(0)
    return visible


def _cell_reduce(visible):
    # per cell coverage %, mean gap and max gap (minutes)
    n_grid, ntime = visible.shape
    dt_min = TIMESTEP_S / 60.0
    cov = np.empty(n_grid)
    mgap = np.empty(n_grid)
    xgap = np.empty(n_grid)
    for g in range(n_grid):
        v = visible[g]
        cov[g] = 100.0 * v.mean()
        if v.all():
            mgap[g] = 0.0
            xgap[g] = 0.0
            continue
        # lengths of the runs of "not visible"
        idx = np.flatnonzero(np.diff(np.concatenate(([1], v.astype(int), [1]))))
        runs = idx[1::2] - idx[0::2]
        if len(runs) == 0:
            mgap[g] = 0.0
            xgap[g] = 0.0
        else:
            mgap[g] = runs.mean() * dt_min
            xgap[g] = runs.max() * dt_min
    return cov, mgap, xgap


def _reference_design_labels(visible):
    # old design-level labels, only used by smoke_test to check equivalence
    n_grid, ntime = visible.shape
    coverage_pct = 100.0 * visible.mean()
    dt_min = TIMESTEP_S / 60.0
    mean_gaps, max_gaps = [], []
    for g in range(n_grid):
        v = visible[g]
        if v.all():
            mean_gaps.append(0.0); max_gaps.append(0.0); continue
        idx = np.flatnonzero(np.diff(np.concatenate(([1], v.astype(int), [1]))))
        runs = idx[1::2] - idx[0::2]
        if len(runs) == 0:
            mean_gaps.append(0.0); max_gaps.append(0.0)
        else:
            mean_gaps.append(runs.mean() * dt_min)
            max_gaps.append(runs.max() * dt_min)
    return coverage_pct, float(np.mean(mean_gaps)), float(np.max(max_gaps))


def compute_cell_labels(design, jds, frs, jd_ut1, epoch_days, obs, up, n_grid):
    visible = _compute_visible(design, jds, frs, jd_ut1, epoch_days, obs, up, n_grid)
    return _cell_reduce(visible)


def _time_arrays(ts):
    y, mo, d, h, mi, se = EPOCH
    jd0, fr0 = jday(y, mo, d, h, mi, se)
    epoch_days = (jd0 + fr0) - 2433281.5
    n_steps = int(WINDOW_DAYS * 86400 / TIMESTEP_S)
    secs = np.arange(n_steps) * TIMESTEP_S
    jds = np.full(n_steps, jd0)
    frs = fr0 + secs / 86400.0
    times = ts.utc(y, mo, d, h, mi, se + secs)
    return jds, frs, times.ut1, epoch_days, n_steps


def generate(batch=BATCH, out_csv="training_data1.csv", verbose=True):
    ts = load.timescale()
    jds, frs, jd_ut1, epoch_days, n_steps = _time_arrays(ts)
    obs, up, n_grid, lat_flat, lon_flat = build_grid()

    designs = []
    for fam, sampler in SAMPLERS.items():
        d = sampler(int(np.ceil(batch[fam] * 1.2)), RNG_SEED)[:batch[fam]]
        for i, des in enumerate(d):
            des["design_id"] = f"{fam}_{i:04d}"
        designs.extend(d)

    # resume: keep designs that are complete, drop half written ones
    done = set()
    if os.path.exists(out_csv):
        existing = pd.read_csv(out_csv)
        if "cell_lat_deg" not in existing.columns:
            raise SystemExit(f"{out_csv} looks like the old design-level file, "
                             f"use a different out_csv.")
        counts = existing.groupby("design_id").size()
        done = set(counts[counts == n_grid].index.astype(str))
        partial = set(counts[counts != n_grid].index.astype(str))
        if partial:
            if verbose:
                print(f"dropping {len(partial)} incomplete design(s) from an interrupted run")
            clean = existing[~existing["design_id"].astype(str).isin(partial)]
            tmp = out_csv + ".tmp"
            clean.to_csv(tmp, index=False)
            os.replace(tmp, out_csv)
        if verbose:
            print(f"resuming: {len(done)} design(s) already done")

    if verbose:
        print(f"cells: {n_grid} | steps: {n_steps} | designs: {len(designs)} | "
              f"step: {TIMESTEP_S}s | window: {WINDOW_DAYS}d")

    t0 = time.time()
    n_new = 0
    for design in designs:
        if design["design_id"] in done:
            continue
        cov, mgap, xgap = compute_cell_labels(design, jds, frs, jd_ut1,
                                              epoch_days, obs, up, n_grid)
        base = {kk: vv for kk, vv in design.items() if kk != "sats"}
        block = {kk: [vv] * n_grid for kk, vv in base.items()}
        block["cell_lat_deg"] = lat_flat
        block["cell_lon_deg"] = lon_flat
        block["coverage_pct"] = cov
        block["mean_gap_min"] = mgap
        block["max_gap_min"] = xgap
        df_block = pd.DataFrame(block).reindex(columns=ALL_COLUMNS)
        # append one full design at a time so a crash never leaves half a design
        df_block.to_csv(out_csv, mode="a", index=False, header=not os.path.exists(out_csv))
        n_new += 1
        if verbose and n_new % 5 == 0:
            el = time.time() - t0
            rem = len(designs) - len(done) - n_new
            print(f"  {n_new} done | {el/n_new:.1f}s per design | eta {el/n_new*rem/60:.1f} min")

    if verbose:
        print(f"finished: {n_new} new design(s) in {(time.time()-t0)/60:.1f} min")
    return out_csv


def smoke_test():
    # tiny run: per-cell labels must add up to the old design-level labels
    global GRID_RES_DEG, WINDOW_DAYS, TIMESTEP_S, WALKER_MAX_SATS
    saved = (GRID_RES_DEG, WINDOW_DAYS, TIMESTEP_S, WALKER_MAX_SATS)
    GRID_RES_DEG, WINDOW_DAYS, TIMESTEP_S, WALKER_MAX_SATS = 10.0, 1, 600, 30

    ts = load.timescale()
    jds, frs, jd_ut1, epoch_days, n_steps = _time_arrays(ts)
    obs, up, n_grid, _, _ = build_grid()
    ok = True
    for fam, sampler in SAMPLERS.items():
        des = sampler(2, RNG_SEED)[0]
        vis = _compute_visible(des, jds, frs, jd_ut1, epoch_days, obs, up, n_grid)
        cov, mgap, xgap = _cell_reduce(vis)
        ocov, omg, oxg = _reference_design_labels(vis)
        good = (abs(cov.mean() - ocov) < 1e-9 and abs(mgap.mean() - omg) < 1e-9
                and abs(xgap.max() - oxg) < 1e-9)
        ok = ok and good
        print(f"  {fam:8s} {'OK' if good else 'MISMATCH'}")
    print("smoke test:", "PASS" if ok else "FAIL")

    GRID_RES_DEG, WINDOW_DAYS, TIMESTEP_S, WALKER_MAX_SATS = saved
    return ok


if __name__ == "__main__":
    # smoke_test()
    generate()
