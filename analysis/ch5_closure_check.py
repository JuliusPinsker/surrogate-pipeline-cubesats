import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# checks of the repeat-ground-track and Molniya designs in sgp4 (Section 5.5):
#   closure:   remaining shift of the ascending equator crossing per repeat cycle (from the generator)
#              and over the whole 30-day window, for every rgt design
#   placement: geodetic latitude and longitude of the first satellite at the epoch against the target point
#   track:     largest distance between the ascending crossings of any satellite and those of the first
#   molniya:   movement of the apogee longitude of the first satellite over the window
import numpy as np, pandas as pd
from skyfield.api import load
from sgp4.api import jday
import generate_cells as g
ts = load.timescale()
jds, frs, ju, ep, _ = g._time_arrays(ts)
y, mo, d, h, mi, se = g.EPOCH
jd0, fr0 = jday(y, mo, d, h, mi, se)


def crossings(e):
    # longitudes of the northward equator crossings of one satellite (e: 3 x ntime, earth fixed)
    z = e[2]; i = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]; w = -z[i] / (z[i + 1] - z[i])
    return np.degrees(np.arctan2(e[1][i] + w * (e[1][i + 1] - e[1][i]), e[0][i] + w * (e[0][i + 1] - e[0][i])))


def fine_times(days, step=10.0):
    secs = np.arange(0.0, days * 86400.0 + 3 * 3600.0, step)
    return np.full(secs.size, jd0), fr0 + secs / 86400.0, ts.utc(y, mo, d, h, mi, se + secs).ut1


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


rows = []
for i, des in enumerate(g.sample_rgt(g.BATCH["rgt"], g.RNG_SEED)):
    q, D = des["repeat_revs"], des["repeat_days"]
    # closure over the window, 2 min steps as in the labels
    e0 = g.propagate_ecef(dict(sats=[des["sats"][0]]), jds, frs, ju, ep)[0]
    lon = crossings(e0)
    cycles = (len(lon) - 1) // q
    window = wrap(lon[q * cycles] - lon[0])
    # placement and common track, 10 s steps over one repeat cycle
    fj, ff, fu = fine_times(D)
    E = g.propagate_ecef(des, fj, ff, fu, ep)
    x, yy, z = E[0][:, 0]
    lat_c = np.arctan2(z, np.hypot(x, yy))
    lat_g = np.degrees(np.arctan(np.tan(lat_c) / (1 - g.E2)))
    dlat, dlon = lat_g - des["target_lat_deg"], wrap(np.degrees(np.arctan2(yy, x)) - des["target_lon_deg"])
    c0 = np.sort(crossings(E[0])[:q] % 360)
    off = 0.0
    for k in range(1, len(E)):
        ck = crossings(E[k])[:q] % 360
        off = max(off, np.max(np.min(np.abs(wrap(ck[:, None] - c0[None, :])), axis=1)))
    rows.append(dict(design=f"rgt_{i:04d}", ratio=f"{q}/{D}", inc=des["inclination_deg"], nsat=des["total_sats"],
                     per_cycle=des["closure_residual_deg"], cycles=cycles, window=window,
                     dlat=dlat, dlon=dlon, track_offset=off))
R = pd.DataFrame(rows)
R.to_csv(OUTDIR / "rgt_closure.csv", index=False)
print(f"rgt, {len(R)} designs")
print("  |shift per repeat cycle| max %.2e deg" % R.per_cycle.abs().max())
print("  |shift over the window| max %.4f deg, median %.4f deg" % (R.window.abs().max(), R.window.abs().median()))
print(R.groupby("ratio").agg(n=("inc", "size"), max_window_shift=("window", lambda s: s.abs().max())).round(4))
print("  first satellite at the epoch vs target: |dlat| max %.4f deg, |dlon| max %.4f deg"
      % (R.dlat.abs().max(), R.dlon.abs().max()))
print("  largest offset of a satellite from the common track: %.5f deg" % R.track_offset.max())

mv, res = [], []
for des in g.sample_molniya(g.BATCH["molniya"], g.RNG_SEED):
    e = g.propagate_ecef(dict(sats=[des["sats"][0]]), jds, frs, ju, ep)[0]
    r = np.linalg.norm(e, axis=0); k = np.where((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]))[0] + 1
    lon = np.degrees(np.arctan2(e[1][k], e[0][k]))
    near = lon[np.abs(wrap(lon - des["target_lon_deg"])) < 20]
    mv.append(abs(wrap(near[-1] - near[0])))
    res.append(abs(des["closure_residual_deg"]))
print(f"molniya, {len(mv)} designs")
print("  |shift per repeat cycle| max %.2e deg" % max(res))
print("  apogee longitude moves by %.2f to %.2f deg over the window (median %.2f)" % (min(mv), max(mv), np.median(mv)))
