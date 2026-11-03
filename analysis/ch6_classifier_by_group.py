import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# Section 6.2: decisions of the classifier of the two-stage model by sampling group (table of the classifier)
# needs analysis/output/oof.npy from ch6_oof_predictions.py
import numpy as np
from common import load_data
df = load_data(); O = np.load(OUTDIR / "oof.npy")
win = float(df.max_gap_min.max()); y = df.max_gap_min.values
pred_noacc = O[3].astype(bool); noacc = np.isclose(y, win); fam = df.family.values
for g in ["walker", "rgt", "lfc", "molniya", "all"]:
    m = (fam == g) if g != "all" else np.ones(len(df), bool)
    tp = (noacc & pred_noacc & m).sum(); fn = (noacc & ~pred_noacc & m).sum(); fp = (~noacc & pred_noacc & m).sum()
    P = (noacc & m).sum()
    rec = tp / P if P else float("nan"); f1 = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) else float("nan")
    print("%-8s no access %6d  recognised %6d  missed %5d  wrongly assigned %5d  recall %.3f  F1 %.3f" % (g, P, tp, fn, fp, rec, f1))
