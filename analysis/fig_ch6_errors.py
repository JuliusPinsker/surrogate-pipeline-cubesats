# Chapter 6 error figures: latitude profiles, error by latitude, permutation importance, error per design.
# reads analysis/output/oof.npy (ch6_oof_predictions.py), design_level.csv (ch6_spatial_and_design_errors.py)
# and permutation_grouped.csv (ch6_permutation_importance_grouped.py); no number is typed in by hand
import numpy as np
import pandas as pd
from plot_style import (plt, save, din461, OUTDIR, COLOR, MARKER, NAME, TARGET_COLOR, TARGET_NAME,
                        LABELLED, PREDICTED, INK2, FULL, CM)
from common import load_data, TARGETS, WINDOW_MIN

df = load_data()
oof = np.load(OUTDIR / "oof.npy")
df["pc"] = oof[0]                                          # predicted coverage
df["px"] = oof[2]                                          # predicted maximum gap (two-stage)
df["ec"] = (df.pc - df.coverage_pct).abs()                 # coverage error
df["ex"] = (df.px - df.max_gap_min).abs()                  # maximum-gap error
df["na"] = np.isclose(df.max_gap_min, WINDOW_MIN)          # point without any access
d = pd.read_csv(OUTDIR / "design_level.csv", index_col=0)


def median_design(fam):
    s = d[d.f == fam].sort_values("pmae")
    return s.index[len(s) // 2]


# --- lat_profiles: labelled vs predicted coverage along latitude for three held-out designs, chosen by rule:
# the design with the median error of the Walker group and of the RGT group, and the design with the largest error
picks = [median_design("walker"), median_design("rgt"), d.pmae.idxmax()]
fig, ax = plt.subplots(1, 3, figsize=(FULL, 6.5 * CM), sharey=True)
for a, did, what in zip(ax, picks, ["median error, Walker", "median error, RGT", "largest error"]):
    r = d.loc[did]
    s = df[df.design_id == did].groupby("cell_lat_deg").agg(y=("coverage_pct", "mean"), p=("pc", "mean"))
    a.plot(s.index, s.y, color=LABELLED, lw=1.5, label="Labelled")
    a.plot(s.index, s.p, color=PREDICTED, lw=1.5, ls="--", label="Predicted")
    a.set_title(f"{did}: {int(r['T'])} satellites,\n{int(r.P)} planes ({what})", loc="left")
    a.set_xlim(34, 74)
    a.set_ylim(0, 110)
    din461(a, "x", "Latitude", "°N", [35, 45, 55, 65, 72])
din461(ax[0], "y", "Coverage", "%", range(0, 101, 20))
for a in ax[1:]:
    a.tick_params(labelleft=False)
ax[0].legend(loc="lower left")
save(fig, "lat_profiles")
print("profiles:", picks)

# --- lat_error: errors and share of points without access per row of latitude
by_lat = df.groupby("cell_lat_deg").agg(ec=("ec", "mean"), ex=("ex", "mean"), na=("na", "mean"))
fig, ax = plt.subplots(1, 3, figsize=(FULL, 6.0 * CM))
series = [(by_lat.ec, TARGET_COLOR["coverage_pct"], "o", "Coverage MAE", "pp"),
          (by_lat.ex, TARGET_COLOR["max_gap_min"], "^", "Maximum-gap MAE", "min"),
          (100 * by_lat.na, INK2, "s", "Points without access", "%")]
for a, (v, col, mk, lab, unit), letter in zip(ax, series, "abc"):
    a.plot(v.index, v.values, color=col, lw=1.4, marker=mk, ms=2.5)
    top = v.max() * 1.15 if v.max() > 0 else 1
    step = 10 ** np.floor(np.log10(top / 4))
    ticks = np.arange(0, top + step, step * np.ceil(top / 4 / step))
    a.set_ylim(0, ticks[-1])
    din461(a, "y", lab, unit, ticks, decimals=0 if ticks[1] >= 1 else 1)
    din461(a, "x", "Latitude", "°N", [35, 45, 55, 65, 72])
    a.set_xlim(34, 74)
    a.set_title(f"({letter})", loc="left", fontweight="bold")
save(fig, "lat_error")

# --- importance: drop of R2 when a group of inputs is shuffled, mean and std over the folds
R = pd.read_csv(OUTDIR / "permutation_grouped.csv")
agg = R.groupby(["target", "inputs"]).d_r2.agg(["mean", "std"])
order = (agg.loc[TARGETS[0]]["mean"] + agg.loc[TARGETS[1]]["mean"]).sort_values().index.tolist()
fig, ax = plt.subplots(1, 3, figsize=(FULL, 7.5 * CM), sharey=True)
for a, t in zip(ax, TARGETS):
    s = agg.loc[t].reindex(order)
    y = np.arange(len(order))
    a.barh(y, s["mean"], xerr=s["std"], color=TARGET_COLOR[t], height=0.6,
           error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    a.axvline(0, color=INK2, lw=0.6)
    a.grid(axis="y", visible=False)
    a.set_title(TARGET_NAME[t], loc="left")
    hi = max(0.1, (s["mean"] + s["std"].fillna(0)).max() * 1.1)
    lo = min(0.0, (s["mean"] - s["std"].fillna(0)).min() * 1.1)
    a.set_xlim(lo, hi)
    step = 10 ** np.floor(np.log10(hi / 3)) * (2 if hi / 10 ** np.floor(np.log10(hi / 3)) > 6 else 1)
    din461(a, "x", "Drop of $R^2$", "", np.arange(0, hi, step), decimals=1 if step < 1 else 0)
ax[0].set_yticks(np.arange(len(order)), [o[0].upper() + o[1:] for o in order])
save(fig, "importance")

# --- design_error: coverage error of every design against inclination and number of satellites
fig, ax = plt.subplots(1, 2, figsize=(FULL, 6.5 * CM), sharey=True)
for fam in ["walker", "lfc", "rgt", "molniya"]:
    s = d[d.f == fam]
    ax[0].scatter(s.inc, s.pmae, s=10, marker=MARKER[fam], color=COLOR[fam], edgecolors="white",
                  linewidths=0.4, label=NAME[fam], zorder=3)
    ax[1].scatter(s["T"], s.pmae, s=10, marker=MARKER[fam], color=COLOR[fam], edgecolors="white",
                  linewidths=0.4, zorder=3)
top = d.pmae.max() * 1.1
step = 10 if top > 40 else 5
yt = np.arange(0, top + step, step)
ax[0].set_ylim(0, yt[-1])
ax[0].set_xlim(35, 105)
ax[1].set_xlim(0, 72)
din461(ax[0], "x", "Inclination", "°", range(40, 101, 10))
din461(ax[1], "x", "Satellites per design", "", range(0, 71, 10))
din461(ax[0], "y", "Coverage MAE of the design", "pp", yt)
ax[1].tick_params(labelleft=False)
ax[0].legend(loc="upper right", ncol=2, handletextpad=0.1, columnspacing=0.6)
save(fig, "design_error")
print("ok")
