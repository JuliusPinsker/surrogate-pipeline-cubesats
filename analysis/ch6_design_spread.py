import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# spread of the satellites of every Walker design (Section 6.6): the satellites are propagated with the
# labelling pipeline to 12 instants in the first day (every 2 h), and at each instant the largest angle
# between two satellites as seen from the centre of the Earth is taken; the median over the 12 instants
# is reported together with the out-of-fold coverage error of the design (design_level.csv)
import numpy as np, pandas as pd
from skyfield.api import load
import generate_cells as g
ts = load.timescale()
jds, frs, ju, ep, _ = g._time_arrays(ts)
sl = slice(0, 720, 60)
J, F, U = [np.ascontiguousarray(x[sl]) for x in (jds, frs, ju)]
rows = []
for i, d in enumerate(g.sample_walker(g.BATCH["walker"], g.RNG_SEED)):
    E = np.array(g.propagate_ecef(d, J, F, U, ep))
    u = E / np.linalg.norm(E, axis=1, keepdims=True)
    big = []
    for t in range(u.shape[2]):
        v = u[:, :, t]
        big.append(np.degrees(np.arccos(np.clip(v @ v.T, -1, 1))).max())
    rows.append(dict(design=f"walker_{i:04d}", T=d["total_sats"], P=d["planes"], F=d["phasing_F"],
                     inc=d["inclination_deg"], largest_separation=np.median(big)))
R = pd.DataFrame(rows).set_index("design")
dl = pd.read_csv(OUTDIR / "design_level.csv", index_col=0)
R = R.join(dl[["pmae"]]).rename(columns={"pmae": "coverage_mae"})
R.to_csv(OUTDIR / "walker_spread.csv")
pd.set_option("display.width", 200)
print("largest angle between two satellites of a Walker design (deg), median over 12 instants")
print("all 260 designs: min %.1f, median %.1f, max %.1f" % (R.largest_separation.min(), R.largest_separation.median(), R.largest_separation.max()))
one = R[R.P == R["T"]]
print("%d designs with one satellite per plane: min %.1f, median %.1f, max %.1f"
      % (len(one), one.largest_separation.min(), one.largest_separation.median(), one.largest_separation.max()))
print("\nfour designs with the largest coverage error")
print(R.sort_values("coverage_mae", ascending=False).head(4).round(1).to_string())
print("\ndesigns whose largest separation is below 120 deg")
print(R[R.largest_separation < 120].round(1).sort_values("largest_separation").to_string())
