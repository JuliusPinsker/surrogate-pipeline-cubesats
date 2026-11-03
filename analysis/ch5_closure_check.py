import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# closure of the repeat ground tracks in sgp4: remaining shift of the ascending equator crossing
# per repeat cycle (from the generator) and over the whole 30-day window for every rgt design;
# for the molniya designs the movement of the apogee longitude over the window
import numpy as np, pandas as pd
from skyfield.api import load
import generate_cells as g
ts = load.timescale()
jds, frs, ju, ep, _ = g._time_arrays(ts)
rows = []
for des in g.sample_rgt(g.BATCH["rgt"], g.RNG_SEED):
    a, ecc, inc, raan, argp, m, n = des["sats"][0]
    e = g.propagate_ecef(dict(sats=[des["sats"][0]]), jds, frs, ju, ep)[0]
    z = e[2]; i = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]; w = -z[i] / (z[i + 1] - z[i])
    lon = np.degrees(np.arctan2(e[1][i] + w * (e[1][i + 1] - e[1][i]), e[0][i] + w * (e[0][i + 1] - e[0][i])))
    q, d = des["repeat_revs"], des["repeat_days"]
    cycles = (len(lon) - 1) // q
    shift = (lon[q * cycles] - lon[0] + 180) % 360 - 180
    rows.append(dict(ratio=f"{q}/{d}", inc=inc, per_cycle=des["closure_residual_deg"], cycles=cycles, window=shift))
R = pd.DataFrame(rows)
print("rgt: |shift per cycle| max %.6f deg, |shift over the window| max %.4f deg" % (R.per_cycle.abs().max(), R.window.abs().max()))
print(R.groupby("ratio").agg(n=("inc", "size"), max_window_shift=("window", lambda s: s.abs().max())).round(4))
mv = []
for des in g.sample_molniya(g.BATCH["molniya"], g.RNG_SEED):
    e = g.propagate_ecef(dict(sats=[des["sats"][0]]), jds, frs, ju, ep)[0]
    r = np.linalg.norm(e, axis=0); k = np.where((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]))[0] + 1
    lon = np.degrees(np.arctan2(e[1][k], e[0][k]))
    near = lon[np.abs((lon - des["target_lon_deg"] + 180) % 360 - 180) < 20]
    mv.append(abs((near[-1] - near[0] + 180) % 360 - 180))
print("molniya: apogee longitude moves by %.2f to %.2f deg over the window (median %.2f)" % (min(mv), max(mv), np.median(mv)))
