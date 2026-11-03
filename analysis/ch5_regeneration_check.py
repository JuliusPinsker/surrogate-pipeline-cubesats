import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# regeneration check: the generator rebuilds all 500 designs with the same parameters, and the
# first and last design of every group (8 designs) are labelled again and compared with the csv
import time, numpy as np, pandas as pd
from skyfield.api import load
import generate_cells as g
from common import DATA_CSV

ts = load.timescale()
jds, frs, ju, ep, n = g._time_arrays(ts)
obs, up, ng, lat, lon = g.build_grid()
df = pd.read_csv(DATA_CSV)
designs = {}
for fam, s in g.SAMPLERS.items():
    d = s(g.BATCH[fam], g.RNG_SEED)
    for i, x in enumerate(d):
        x["design_id"] = f"{fam}_{i:04d}"
    designs[fam] = d
print({f: len(v) for f, v in designs.items()})
P = pd.DataFrame([{k: v for k, v in x.items() if k != "sats"} for d in designs.values() for x in d]).set_index("design_id")
D = df.groupby("design_id").first()
cols = [c for c in P.columns if c in D.columns and c != "family"]
diff = sum(int((~np.isclose(P[c].astype(float).fillna(-1), D.loc[P.index, c].astype(float).fillna(-1),
                            rtol=0, atol=1e-9)).sum()) for c in cols)
print("design parameter mismatches over 500 designs:", diff, "| ids equal:", set(P.index) == set(D.index))
for fam in ["walker", "rgt", "molniya", "lfc"]:
    for idx in (0, len(designs[fam]) - 1):
        des = designs[fam][idx]; t0 = time.time()
        cov, mg, xg = g.compute_cell_labels(des, jds, frs, ju, ep, obs, up, ng)
        sub = df[df.design_id == des["design_id"]]
        ok = np.array_equal(sub.cell_lat_deg.values, lat) and np.array_equal(sub.cell_lon_deg.values, lon)
        print(des["design_id"], des["total_sats"], "grid order ok", ok, "max abs diff cov/mgap/xgap",
              np.abs(sub.coverage_pct.values - cov).max(), np.abs(sub.mean_gap_min.values - mg).max(),
              np.abs(sub.max_gap_min.values - xg).max(), f"{time.time() - t0:.1f}s", flush=True)
