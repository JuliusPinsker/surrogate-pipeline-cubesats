# Chapter 6 result figures: learning curve, design-level coverage, external benchmark and global grid.
# every number is read from the result files of the run (nothing is typed in by hand):
#   results/learning_curve.csv            (learning_curve.py)
#   analysis/output/oof.npy               (analysis/ch6_oof_predictions.py)
#   results/benchmark_predictions.csv     (evaluate_real_anchors.py)
#   results/global_grid_predictions.csv   (global_generalisation.py)
import numpy as np
import pandas as pd
from plot_style import (plt, save, din461, OUTDIR, COLOR, MARKER, NAME, TARGET_COLOR, TARGET_NAME,
                        LABELLED, PREDICTED, INK2, GRID, FULL, CM)
from common import load_data, TARGETS

# --- learning_curve: mean and std of R2 over the repeated test sets
lc = pd.read_csv("results/learning_curve.csv")
sizes = sorted(lc.designs.unique())
fig, a = plt.subplots(figsize=(FULL * 0.75, 7.0 * CM))
for t, mk in zip(TARGETS, ["o", "s", "^"]):
    s = lc[lc.target == t].sort_values("designs")
    a.errorbar(s.designs, s.r2_mean, yerr=s.r2_std, color=TARGET_COLOR[t], marker=mk, ms=4, lw=1.4,
               capsize=2.5, elinewidth=0.8, label=TARGET_NAME[t])
a.set_xlim(20, 430)
lo = np.floor(10 * (lc.r2_mean - lc.r2_std).min()) / 10
a.set_ylim(lo, 1.0)
din461(a, "x", "Training designs", "", [0, 100, 200, 300, 400])
din461(a, "y", "$R^2$ on the test designs", "", np.round(np.arange(lo, 1.001, 0.1), 1), decimals=1)
a.legend(loc="lower right")
save(fig, "learning_curve")

# --- design_coverage: labelled vs out-of-fold predicted mean coverage, one marker per design
df = load_data()
oof = np.load(OUTDIR / "oof.npy")                              # row 0 = coverage predictions
per_design = df.assign(p=oof[0]).groupby("design_id").agg(
    y=("coverage_pct", "mean"), p=("p", "mean"), f=("family", "first"))
fig, a = plt.subplots(figsize=(FULL * 0.6, FULL * 0.6))
a.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls="--", zorder=1)   # perfect agreement
for fam in ["walker", "lfc", "rgt", "molniya"]:
    s = per_design[per_design.f == fam]
    a.scatter(s.y, s.p, s=12, marker=MARKER[fam], color=COLOR[fam], edgecolors="white",
              linewidths=0.4, label=f"{NAME[fam]} ({len(s)})", zorder=3)
a.set_xlim(0, 110)
a.set_ylim(0, 110)
a.set_aspect("equal")
din461(a, "x", "Labelled mean coverage", "%", range(0, 101, 20))
din461(a, "y", "Predicted mean coverage", "%", range(0, 101, 20))
a.legend(loc="upper left", handletextpad=0.2)
save(fig, "design_coverage")

# --- benchmark_coverage: labelled vs predicted mean coverage of the 9 real constellations
b = pd.read_csv("results/benchmark_predictions.csv")
m = b.groupby("constellation").agg(lab=("coverage_pct", "mean"), pred=("cov_pred", "mean"),
                                   n=("n_satellites", "first"), alt=("mean_altitude_km", "first"),
                                   inc=("mean_inclination_deg", "first"))
lo_alt, hi_alt = df.altitude_km.min(), df.altitude_km.max()
lo_sat, hi_sat = df.total_sats.min(), df.total_sats.max()
lo_inc, hi_inc = df.inclination_deg.min(), df.inclination_deg.max()
m["inside"] = m.alt.between(lo_alt, hi_alt) & m.n.between(lo_sat, hi_sat) & m.inc.between(lo_inc, hi_inc)
m = m.sort_values(["inside", "lab"], ascending=[False, True])
fig, a = plt.subplots(figsize=(FULL * 0.8, 7.5 * CM))
y = np.arange(len(m))[::-1]
for yi, (_, r) in zip(y, m.iterrows()):
    a.plot([r.lab, r.pred], [yi, yi], color=GRID, lw=2.0, zorder=1, solid_capstyle="round")
a.scatter(m.lab, y, s=28, marker="o", color=LABELLED, zorder=3, label="Labelled")
a.scatter(m.pred, y, s=28, marker="D", color=PREDICTED, zorder=3, label="Predicted")
a.set_yticks(y, [nm + (" (within the ranges)" if ins else "") for nm, ins in zip(m.index, m.inside)])
a.grid(axis="y", visible=False)
lo = 10 * np.floor(min(m.lab.min(), m.pred.min()) / 10)
a.set_xlim(lo - 2, 106)
din461(a, "x", "Mean coverage over the 1938 grid points", "%", range(int(lo), 101, 10))
a.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
save(fig, "benchmark_coverage")

# --- global_grid: mean absolute error of each target per latitude band of the global grid
G = pd.read_csv("results/global_grid_predictions.csv")
bands = sorted(G.band.unique())
fig, axs = plt.subplots(1, 3, figsize=(FULL, 6.5 * CM))
for a, t in zip(axs, TARGETS):
    e = (G[t + "_pred"] - G[t]).abs().groupby(G.band).mean().reindex(bands)
    a.bar(range(len(bands)), e.values, color=TARGET_COLOR[t], width=0.7)
    a.set_xticks(range(len(bands)), [bb.split(" ", 1)[0] for bb in bands])
    a.grid(axis="x", visible=False)
    a.set_title(TARGET_NAME[t], loc="left")
    top = e.max() * 1.15
    step = 10 ** np.floor(np.log10(top / 4))
    ticks = np.arange(0, top + step, step * np.ceil(top / 4 / step))
    din461(a, "y", "MAE", "pp" if t == "coverage_pct" else "min", ticks)
    a.set_xlabel("Part of the grid")
save(fig, "global_grid")
print("parts of the grid:", bands)
