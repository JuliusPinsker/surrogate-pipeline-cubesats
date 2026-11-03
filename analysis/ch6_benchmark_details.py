import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# details of the external benchmark (Section 6.9), from results/benchmark_predictions.csv
# written by evaluate_real_anchors.py
import numpy as np, pandas as pd
from common import WINDOW_MIN
real = pd.read_csv("results/benchmark_predictions.csv")
pd.set_option("display.width", 250)
R = real.groupby("constellation").agg(planes=("planes_used", "first"), cov=("coverage_pct", "mean"), covp=("cov_pred", "mean"),
                                      covmin=("coverage_pct", "min"), covmax=("coverage_pct", "max"),
                                      cov_pred_min=("cov_pred", "min"), cov_pred_max=("cov_pred", "max"),
                                      mg=("mean_gap_min", "mean"), mgp=("mg_pred", "mean"),
                                      xg=("max_gap_min", "mean"), xgp=("xg_pred", "mean"), xgmax=("max_gap_min", "max"),
                                      xg_window_pred=("xg_pred", lambda s: int(np.isclose(s, WINDOW_MIN).sum())))
print(R.round(1).to_string())
g = real[real.constellation == "Globalstar"]
print("globalstar: label std coverage %.2f, mean gap %.2f, max gap %.2f | correlation coverage %.3f, mean gap %.3f, max gap %.3f" % (
    g.coverage_pct.std(), g.mean_gap_min.std(), g.max_gap_min.std(),
    np.corrcoef(g.coverage_pct, g.cov_pred)[0, 1], np.corrcoef(g.mean_gap_min, g.mg_pred)[0, 1],
    np.corrcoef(g.max_gap_min, g.xg_pred)[0, 1]))

# points without access in the labels and in the predictions of the maximum gap, per constellation
for name, s in real.groupby("constellation"):
    lab = np.isclose(s.max_gap_min, WINDOW_MIN)
    pre = np.isclose(s.xg_pred, WINDOW_MIN)
    if lab.any() or pre.any():
        print(f"{name}: labelled without access {lab.sum()} (latitudes {s.latitude[lab].min():.0f} to "
              f"{s.latitude[lab].max():.0f} N), predicted {pre.sum()}, both {(lab & pre).sum()}")
