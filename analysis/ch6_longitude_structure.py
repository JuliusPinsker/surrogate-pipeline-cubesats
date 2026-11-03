import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# longitude structure of the labels (Section 6.4): variance across longitude inside one design and
# one row of latitude, averaged over designs and rows, as a share of the total variance of the target;
# with oof.npy present also how much of that structure the out-of-fold predictions reproduce
import numpy as np, pandas as pd
from common import TARGETS, DATA_CSV

path = sys.argv[1] if len(sys.argv) > 1 else DATA_CSV
df = pd.read_csv(path)
print("dataset:", path)
for t in TARGETS:
    within = df.groupby(["design_id", "cell_lat_deg"])[t].var(ddof=0).mean()
    print(f"  {t:13s} within-row longitude variance / total variance = {100 * within / df[t].var(ddof=0):.4f} %")
rng = df.groupby(["family", "design_id", "cell_lat_deg"]).coverage_pct.agg(lambda s: s.max() - s.min())
print("  coverage range across the 51 points of a row, mean per group (pp):",
      rng.groupby("family").mean().round(2).to_dict(), "| largest", round(rng.max(), 1), rng.idxmax()[:2])
for t in TARGETS:
    def own_share(s):
        v = s[t].var(ddof=0)
        return np.nan if v < 1e-12 else s.groupby("cell_lat_deg")[t].var(ddof=0).mean() / v
    share = df.groupby(["family", "design_id"]).apply(own_share)
    print(f"  per design, share of its own {t} variance along longitude (%, designs with a varying label):")
    print((100 * share.groupby("family").agg(["median", lambda x: x.quantile(0.75), "max"])
           .set_axis(["median", "upper quartile", "max"], axis=1)).round(2).to_string())

oof = OUTDIR / "oof.npy"
if path == DATA_CSV and oof.exists():
    O = np.load(oof)
    for i, t in enumerate(TARGETS):
        df["p"] = O[i]
        g = df.groupby(["design_id", "cell_lat_deg"])
        dy = df[t] - g[t].transform("mean")          # deviation from the row mean, labels
        dp = df["p"] - g["p"].transform("mean")      # the same for the predictions
        m = df.family.isin(["rgt", "molniya"]).to_numpy()
        for name, sel in (("all", np.ones(len(df), bool)), ("rgt+molniya", m)):
            r = np.corrcoef(dy[sel], dp[sel])[0, 1]
            r2 = 1 - ((dy[sel] - dp[sel]) ** 2).sum() / (dy[sel] ** 2).sum()
            print(f"  longitude pattern, {t:13s} {name:12s}: correlation {r:.3f}, R2 of the deviations {r2:.3f}")
        if t == "coverage_pct":
            sp, sl = g["p"].std(ddof=1), g[t].std(ddof=1)     # spread across the 51 points of a row
            print(f"  standard deviation across a row (pp), predictions: mean {sp.mean():.3f}, max {sp.max():.3f}"
                  f" | labels: mean {sl.mean():.3f}, max {sl.max():.3f}")
