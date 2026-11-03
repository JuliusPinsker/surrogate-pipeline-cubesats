import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# Section 6.1: distribution of the out-of-fold coverage errors (text next to the error histogram)
# needs analysis/output/oof.npy from ch6_oof_predictions.py
import numpy as np
from common import load_data
df = load_data(); O = np.load(OUTDIR / "oof.npy")
y = df.coverage_pct.values; e = O[0] - y; ae = np.abs(e); fam = df.family.values
print("MAE %.2f  median AE %.2f  p90 %.2f  p99 %.2f" % (ae.mean(), np.median(ae), np.percentile(ae, 90), np.percentile(ae, 99)))
print("mean signed %.2f  median signed %.2f  above %.1f%%  below %.1f%%" % (e.mean(), np.median(e), 100*(e > 0).mean(), 100*(e < 0).mean()))
for thr in [5, 10, 20]:
    print("share |e| <= %d pp: %.1f%%" % (thr, 100*(ae <= thr).mean()))
for g in ["walker", "rgt", "molniya", "lfc"]:
    m = fam == g
    print("%-8s bias %.2f  median %.2f  |e|<=5 %.1f%%  |e|<=10 %.1f%%  |e|>20 %.1f%%" % (
        g, e[m].mean(), np.median(e[m]), 100*(ae[m] <= 5).mean(), 100*(ae[m] <= 10).mean(), 100*(ae[m] > 20).mean()))
