# generates the synthetic per-cell training dataset (one row per design and grid cell)
import os
import time
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from scipy.optimize import brentq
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


def lhs_unit(n, d, seed):
    # latin hypercube sample on the unit cube, every dimension is mapped by the sampler itself
    return LatinHypercube(d=d, seed=seed).random(n)


def scale(u, lo, hi):
    # continuous quantity: linear map of the unit interval
    return lo + u * (hi - lo)


def scale_int(u, lo, hi):
    # whole number lo..hi: the unit interval is cut into hi-lo+1 equal parts, so every value is
    # drawn equally often (rounding would give the two end values only half an interval)
    return lo + min(int(u * (hi - lo + 1)), hi - lo)


def mean_motion_rad_min(a_km):
    return np.sqrt(MU / a_km ** 3) * 60.0


def a_from_revs_per_day(revs_per_day):
    n_rad_s = revs_per_day * 2 * np.pi / 86400.0
    return (MU / n_rad_s ** 2) ** (1 / 3)


# --- repeat condition with J2 after Shin et al. (2021) -------------------------------------
# wgs72 constants, the ones sgp4 itself uses, and the rotation rate behind the gmst of TEME_to_ITRF
MU72, RE72, J2_72 = 398600.8, 6378.135, 0.001082616
EARTH_RATE = 7.2921158553e-5          # rad/s


def j2_rates(a, inc_rad, ecc=0.0):
    # secular rates under J2: mean motion, node, perigee, mean anomaly (rad/s)
    # (Shin eqs. 7-9 cut after the J2 terms, written here for any eccentricity)
    n = np.sqrt(MU72 / a ** 3)
    eta = np.sqrt(1.0 - ecc ** 2)
    k = 0.75 * J2_72 * (RE72 / (a * eta ** 2)) ** 2 * n
    si2 = np.sin(inc_rad) ** 2
    return (n, -2.0 * k * np.cos(inc_rad), k * (4.0 - 5.0 * si2),
            k * eta * (2.0 - 3.0 * si2))


def a_repeat_j2(revs, days, inc_deg, ecc=0.0):
    # semi-major axis that closes the track after `revs` revolutions in `days` nodal days (Shin eq. 6)
    inc = np.radians(inc_deg)

    def f(a):
        n, node, perigee, anomaly = j2_rates(a, inc, ecc)
        return revs * (EARTH_RATE - node) - days * (n + perigee + anomaly)
    return brentq(f, RE72 + 150.0, 60000.0, xtol=1e-9)


def _kozai_input(n_secular, inc_deg, ecc=0.0):
    # sgp4 reads the mean motion as a kozai value and converts it, so that conversion is inverted
    from sgp4.model import Satrec as PySatrec

    def f(nk):
        s = PySatrec()
        s.sgp4init(WGS72, 'i', 1, 26800.0, 0, 0, 0, ecc, 0.0, np.radians(inc_deg), 0.0, nk, 0.0)
        return s.no_unkozai - n_secular
    return brentq(f, n_secular * 0.99, n_secular * 1.01, xtol=1e-14)


def _node_lon_drift(n_rad_min, inc_deg, revs, days, ecc=0.0, argp_deg=0.0, step_s=10.0):
    # shift of the ascending equator crossing after one repeat cycle in sgp4 (+ east, - west), deg
    ts = load.timescale()
    y, mo, d, h, mi, se = EPOCH
    jd0, fr0 = jday(y, mo, d, h, mi, se)
    s = make_satrec(0.0, ecc, inc_deg, 0.0, argp_deg, 0.0, (jd0 + fr0) - 2433281.5, n_rad_min)
    secs = np.arange(0.0, days * 86400.0 + 14 * 3600.0, step_s)
    _, r, v = s.sgp4_array(np.full(secs.size, jd0), fr0 + secs / 86400.0)
    rI, _ = TEME_to_ITRF(ts.utc(y, mo, d, h, mi, se + secs).ut1, r.T, v.T)
    z = rI[2]
    i = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
    w = -z[i] / (z[i + 1] - z[i])
    lon = np.degrees(np.arctan2(rI[1][i] + w * (rI[1][i + 1] - rI[1][i]),
                                rI[0][i] + w * (rI[0][i + 1] - rI[0][i])))
    return (lon[revs] - lon[0] + 180.0) % 360.0 - 180.0


def repeat_mean_motion(revs, days, inc_deg, ecc=0.0, argp_deg=0.0, tol_deg=1e-4):
    # J2 repeat condition -> kozai input for sgp4 -> secant steps on the drift sgp4 still shows
    # returns the J2 semi-major axis, the sgp4 input mean motion and the remaining drift per cycle
    a = a_repeat_j2(revs, days, inc_deg, ecc)
    n0 = _kozai_input(np.sqrt(MU72 / a ** 3) * 60.0, inc_deg, ecc)
    f0 = _node_lon_drift(n0, inc_deg, revs, days, ecc, argp_deg)
    if abs(f0) < tol_deg:
        return a, n0, f0
    n1 = n0 * (1.0 + 1e-6)
    f1 = _node_lon_drift(n1, inc_deg, revs, days, ecc, argp_deg)
    for _ in range(10):
        n0, f0, n1 = n1, f1, n1 - f1 * (n1 - n0) / (f1 - f0)
        f1 = _node_lon_drift(n1, inc_deg, revs, days, ecc, argp_deg)
        if abs(f1) < tol_deg:
            break
    return a, n1, f1


def _gmst_epoch():
    from skyfield.sgp4lib import theta_GMST1982
    return theta_GMST1982(load.timescale().utc(*EPOCH).ut1, 0.0)[0]


def cgt_elements(lat_deg, lon_deg, inc_deg, revs, days, nsat):
    # reference satellite over the target at the epoch (Shin eqs. 12-13), the others on the same
    # track: planes 360/N apart and the phase shift that keeps them on it (Shin eqs. 10-11)
    phi_c = np.arctan((1.0 - E2) * np.tan(np.radians(lat_deg)))      # geocentric latitude
    inc = np.radians(inc_deg)
    u0 = np.arcsin(np.sin(phi_c) / np.sin(inc))                      # ascending part of the track
    raan0 = np.radians(lon_deg) + _gmst_epoch() - np.arctan2(np.cos(inc) * np.sin(u0), np.cos(u0))
    d_raan = 2.0 * np.pi / nsat
    d_u = -(revs / days) * d_raan
    return [(np.degrees(raan0 + j * d_raan) % 360.0, np.degrees(u0 + j * d_u) % 360.0)
            for j in range(nsat)]


# each sampler returns designs with a "sats" list of (a, ecc, inc, raan, argp, M[, n])
def sample_walker(n, seed):
    # altitude, inclination, planes, provisional total, phasing
    designs = []
    for u in lhs_unit(n, 5, seed):
        alt, inc = scale(u[0], 400.0, 1500.0), scale(u[1], 40.0, 100.0)
        planes = scale_int(u[2], 1, 20)
        tot = scale_int(u[3], max(10, planes), WALKER_MAX_SATS)   # at least one satellite per plane
        spp = tot // planes
        tot = spp * planes
        F = scale_int(u[4], 0, planes - 1)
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
    # repeat ratio, inclination, target latitude (fraction of its admissible range),
    # target longitude, number of satellites
    repeat_options = [(14, 1), (15, 1), (29, 2), (43, 3)]
    designs = []
    for u in lhs_unit(n, 5, seed):
        revs, days = repeat_options[scale_int(u[0], 0, len(repeat_options) - 1)]
        inc = scale(u[1], 40.0, 100.0)
        # the track reaches latitudes up to min(i, 180-i); the target stays 1 deg below that
        lat_hi = min(REGION["lat_max"], min(inc, 180.0 - inc) - 1.0)
        tlat = scale(u[2], REGION["lat_min"], lat_hi)
        tlon = scale(u[3], REGION["lon_min"], REGION["lon_max"])
        nsat = scale_int(u[4], 6, 24)
        a, n_rm, resid = repeat_mean_motion(revs, days, inc)
        sats = [(a, 0.0, inc, raan, 0.0, m, n_rm)
                for raan, m in cgt_elements(tlat, tlon, inc, revs, days, nsat)]
        designs.append(dict(family="rgt", repeat_revs=revs, repeat_days=days,
                            inclination_deg=inc, altitude_km=a - AE, raan_deg=sats[0][3],
                            total_sats=nsat, planes=nsat, target_lat_deg=tlat,
                            target_lon_deg=tlon, closure_residual_deg=resid, sats=sats))
    return designs


def sample_molniya(n, seed):
    # eccentricity, longitude of the apogee, number of satellites; 2 revolutions per nodal day
    # with the J2 repeat condition, so the two apogees stay at fixed longitudes
    inc, argp = 63.4, 270.0
    designs = []
    for u in lhs_unit(n, 3, seed):
        ecc = scale(u[0], 0.60, 0.74)
        tlon = scale(u[1], REGION["lon_min"], REGION["lon_max"])
        nsat = scale_int(u[2], 2, 12)
        a, n_rm, resid = repeat_mean_motion(2, 1, inc, ecc, argp)
        # argument of perigee 270 deg puts the apogee at argument of latitude 90 deg, which lies
        # 90 deg of right ascension after the node; the first satellite is at apogee at the epoch
        raan = (tlon + np.degrees(_gmst_epoch()) - 90.0) % 360.0
        sats = [(a, ecc, inc, raan, argp, (180.0 + k * 360.0 / nsat) % 360.0, n_rm)
                for k in range(nsat)]
        designs.append(dict(family="molniya", eccentricity=ecc, inclination_deg=inc,
                            argp_deg=argp, raan_deg=raan, total_sats=nsat,
                            perigee_alt_km=a * (1 - ecc) - AE, target_lon_deg=tlon,
                            closure_residual_deg=resid, sats=sats))
    return designs


def sample_lfc(n, seed):
    # planes, satellites per plane, altitude, inclination, phasing
    designs = []
    for u in lhs_unit(n, 5, seed):
        No, Nso = scale_int(u[0], 2, 8), scale_int(u[1], 2, 8)
        alt, inc = scale(u[2], 400.0, 1500.0), scale(u[3], 40.0, 100.0)
        Nc = scale_int(u[4], 0, No - 1)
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
    "target_lat_deg", "target_lon_deg", "closure_residual_deg",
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


def make_satrec(a, ecc, inc, raan, argp, M, epoch_days, n_rad_min=None):
    # n_rad_min overrides the two-body mean motion (used by the repeat-ground-track group)
    if n_rad_min is None:
        n_rad_min = mean_motion_rad_min(a)
    s = Satrec()
    s.sgp4init(WGS72, 'i', 1, epoch_days, 0.0, 0.0, 0.0,
               ecc, np.radians(argp), np.radians(inc),
               np.radians(M), n_rad_min, np.radians(raan))
    return s


def propagate_ecef(design, jds, frs, jd_ut1, epoch_days):
    # batched sgp4 for all satellites, then teme -> earth fixed (nsat, 3, ntime)
    # element tuples are (a, ecc, inc, raan, argp, M) with an optional 7th entry, the mean motion
    recs = [make_satrec(*el[:6], epoch_days, *el[6:]) for el in design["sats"]]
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


def generate(batch=BATCH, out_csv="training_data2.csv", verbose=True):
    ts = load.timescale()
    jds, frs, jd_ut1, epoch_days, n_steps = _time_arrays(ts)
    obs, up, n_grid, lat_flat, lon_flat = build_grid()

    designs = []
    for fam, sampler in SAMPLERS.items():
        # exactly one complete latin hypercube per group, every draw is a valid design
        d = sampler(batch[fam], RNG_SEED)
        assert len(d) == batch[fam]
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
        ids = {d["design_id"] for d in designs}
        done = set(counts[counts == n_grid].index.astype(str)) & ids   # only designs of this run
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
