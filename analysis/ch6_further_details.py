import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"
# further numbers of Chapter 6 that the other parts do not print, all from the out-of-fold predictions
# (analysis/output/oof.npy, written by ch6_oof_predictions.py) and design_level.csv:
#   predictions outside the possible range (Section 6.2)
#   accuracy at the level of a design (Section 6.2)
#   points misassigned or missed by the classifier, mean gap within the intermittent regime (Section 6.4)
#   maximum-gap error and points without access by row of latitude (Section 6.5)
#   coverage error by plane structure of the designs of the Walker pattern and the designs with the largest errors (Section 6.7)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import load_data, TARGETS, WINDOW_MIN


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


df = load_data()
O = np.load(OUTDIR / "oof.npy")
df["pc"], df["pm"], df["px"] = O[0], O[1], O[2]
df["na"] = np.isclose(df.max_gap_min, WINDOW_MIN)
pd.set_option("display.width", 200)

print("--- predictions outside the possible range ---")
print("coverage above 100 %%: %.1f %% of the points, below 0: %.1f %%" % (100 * (df.pc > 100).mean(), 100 * (df.pc < 0).mean()))
print("coverage MAE as predicted %.2f, limited to 0..100: %.2f" % ((df.pc - df.coverage_pct).abs().mean(),
      (df.pc.clip(0, 100) - df.coverage_pct).abs().mean()))
for t, c in (("mean_gap_min", "pm"), ("max_gap_min", "px")):
    print("%s: negative predictions %.1f %% of the points, MAE as predicted %.1f, negative set to zero %.1f"
          % (t, 100 * (df[c] < 0).mean(), (df[c] - df[t]).abs().mean(), (df[c].clip(lower=0) - df[t]).abs().mean()))

print("\n--- accuracy at the level of a design (mean over the 1938 points) ---")
d = df.groupby("design_id").agg(f=("family", "first"), y=("coverage_pct", "mean"), p=("pc", "mean"))
e = (d.p - d.y).abs()
print("MAE %.2f, median %.2f, R2 %.3f, rank correlation %.3f" % (e.mean(), e.median(), r2(d.y, d.p), spearmanr(d.y, d.p)[0]))
print("largest error per group:", e.groupby(d.f).max().round(1).to_dict(), "| largest overall", e.idxmax(), round(e.max(), 1))

print("\n--- classifier of the maximum gap: misassigned and missed points ---")
flag = np.isclose(df.px, WINDOW_MIN)                         # the two-stage model returns the window for its class
wrong = flag & ~df.na
missed = ~flag & df.na
print("misassigned %d: true maximum gap median %.0f min, coverage median %.1f %%"
      % (wrong.sum(), df.max_gap_min[wrong].median(), df.coverage_pct[wrong].median()))
print("missed %d: predicted maximum gap median %.0f min" % (missed.sum(), df.px[missed].median()))
print("misassigned share of the intermittent points: %.2f %%" % (100 * wrong.sum() / ((df.max_gap_min > 0) & ~df.na).sum()))

print("\n--- mean gap within the intermittent regime, without the misassigned points ---")
inter = (df.max_gap_min > 0) & ~df.na
for name, sel in [("all", inter)] + [(f, inter & (df.family == f)) for f in ["walker", "rgt", "molniya", "lfc"]]:
    k = sel & ~wrong
    print("%-8s n %6d  R2 %.3f  MAE %.0f min" % (name, k.sum(), r2(df.mean_gap_min[k], df.pm[k]),
                                                (df.pm[k] - df.mean_gap_min[k]).abs().mean()))

print("\n--- maximum-gap error and points without access by row of latitude ---")
lat = df.groupby("cell_lat_deg").agg(xmae=("px", lambda s: 0), na=("na", "mean"))
lat["xmae"] = (df.px - df.max_gap_min).abs().groupby(df.cell_lat_deg).mean()
south = lat[lat.index <= 54]
north = lat[lat.index >= 55]
print("up to 54 N: maximum-gap MAE %.0f to %.0f min" % (south.xmae.min(), south.xmae.max()))
print("from 55 N: maximum-gap MAE %.0f to %.0f min, largest at %.0f N" % (north.xmae.min(), north.xmae.max(), north.xmae.idxmax()))
print("southernmost latitude with points without access: %.0f N; share at 72 N: %.1f %%"
      % (lat[lat.na > 0].index.min(), 100 * lat.na.loc[72.0]))

print("\n--- designs of the Walker pattern (Walker and lattice-flower groups) by plane structure ---")
w = pd.read_csv(OUTDIR / "design_level.csv", index_col=0)
w = w[w.f.isin(["walker", "lfc"])].copy()
w["S"] = w["T"] / w["P"]
w["signed"] = (w.p - w.y)
kind = np.select([(w.P >= 3) & (w.S >= 3), (w.P == 1), (w.S == 1), (w.P == 2) | (w.S == 2)],
                 ["at least 3 planes and 3 per plane", "single plane", "one per plane, several planes",
                  "two planes or two per plane"], "other")
w["kind"] = kind
print(w.groupby("kind").agg(n=("pmae", "size"), coverage_mae=("pmae", "mean"), mean_signed=("signed", "mean")).round(1).to_string())
print("\nfour designs of the Walker pattern with the largest coverage error (point MAE), signed design-level error")
print(w.sort_values("pmae", ascending=False).head(4)[["T", "P", "inc", "pmae", "signed"]].round(1).to_string())

print("\n--- coverage along the latitude for the three designs of Figure lat_profiles ---")
# same rule as fig_ch6_errors.py: median error of the Walker and of the RGT group, and the largest error
dl = pd.read_csv(OUTDIR / "design_level.csv", index_col=0)
def median_design(fam):
    s = dl[dl.f == fam].sort_values("pmae")
    return s.index[len(s) // 2]
for did in [median_design("walker"), median_design("rgt"), dl.pmae.idxmax()]:
    s = df[df.design_id == did].groupby("cell_lat_deg").agg(y=("coverage_pct", "mean"), p=("pc", "mean"))
    r = dl.loc[did]
    d = (s.p - s.y).to_numpy()
    first5 = s.index[np.argmax(np.abs(d) >= 5)] if (np.abs(d) >= 5).any() else None
    cross = [s.index[k + 1] for k in range(len(d) - 1) if d[k] > 0 >= d[k + 1] or d[k] < 0 <= d[k + 1]]
    print(f"{did}: {int(r['T'])} satellites, {int(r.P)} planes, inclination {r.inc:.1f} deg | labels {s.y.iloc[0]:.1f} to "
          f"{s.y.iloc[-1]:.1f} (range {s.y.min():.1f}-{s.y.max():.1f}) | predictions {s.p.iloc[0]:.1f} to {s.p.iloc[-1]:.1f} "
          f"(range {s.p.min():.1f}-{s.p.max():.1f}) | first latitude with |prediction - label| >= 5 pp: {first5}"
          f" | prediction crosses the labels at {cross}")
