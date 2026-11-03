# Chapter 6 error figures: latitude profiles, error by latitude, permutation importance, error per design
# needs analysis/output/oof.npy and design_level.csv (from ch6_oof_predictions.py and ch6_spatial_and_design_errors.py)
import numpy as np
import pandas as pd
from plot_style import plt, save, OUTDIR, COLOR, MARKER, NAME, INK, INK2
from common import load_data

df = load_data()
oof = np.load(OUTDIR / "oof.npy")
df["pc"] = oof[0]                                          # predicted coverage
df["px"] = oof[2]                                          # predicted maximum gap (two-stage)
df["ec"] = (df.pc - df.coverage_pct).abs()                 # coverage error
df["ex"] = (df.px - df.max_gap_min).abs()                  # maximum-gap error
df["na"] = np.isclose(df.max_gap_min, 43200)               # point without any access

# --- lat_profiles: labelled vs predicted coverage along latitude for three held-out designs
examples = [("walker_0001", "Walker, 42 satellites, 7 planes\n(median error of its group)"),
            ("rgt_0078", "RGT, 10 satellites\n(median error of its group)"),
            ("walker_0142", "Walker, 20 satellites, 20 planes\n(largest error of all designs)")]
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True)
for a, (did, title) in zip(ax, examples):
    s = df[df.design_id == did].groupby("cell_lat_deg").agg(y=("coverage_pct", "mean"), p=("pc", "mean"))
    a.plot(s.index, s.y, color=COLOR["walker"], lw=1.8, label="Labelled")
    a.plot(s.index, s.p, color=COLOR["rgt"], lw=1.8, ls="--", label="Predicted")
    a.set_title(title, fontsize=8, color=INK); a.set_xlabel("Latitude (°N)")
    a.set_xticks([35, 45, 55, 65, 72]); a.set_ylim(0, 102)
ax[0].set_ylabel("Coverage (%)"); ax[0].legend(loc="lower left", fontsize=8)
fig.tight_layout(w_pad=1.0)
save(fig, "lat_profiles")

# --- lat_error: errors and share of no-access points per row of latitude
by_lat = df.groupby("cell_lat_deg").agg(ec=("ec", "mean"), ex=("ex", "mean"), na=("na", "mean"))
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.4))
ax[0].plot(by_lat.index, by_lat.ec, color=COLOR["walker"], lw=1.8, marker="o", ms=3)
ax[0].set_ylabel("Coverage MAE (pp)"); ax[0].set_ylim(0, 8.5)
ax[1].plot(by_lat.index, by_lat.ex, color=COLOR["rgt"], lw=1.8, marker="^", ms=3)
ax[1].set_ylabel("Maximum-gap MAE (min)")
ax[2].plot(by_lat.index, 100 * by_lat.na, color=COLOR["molniya"], lw=1.8, marker="s", ms=3)
ax[2].set_ylabel("Points without access (%)")
for a, letter in zip(ax, "abc"):
    a.set_xlabel("Latitude (°N)"); a.set_xticks([35, 45, 55, 65, 72])
    a.text(-0.3, 1.04, f"({letter})", transform=a.transAxes, fontsize=9, fontweight="bold", color=INK)
fig.tight_layout(w_pad=1.2)
save(fig, "lat_error")

# --- importance: drop of R2 when a group of inputs is shuffled (values from ch6_permutation_importance_grouped.py)
mean_drop = {
    "Coverage":    {"Satellites and planes": 0.289, "Inclination": 0.272, "Latitude": 0.247, "Orbit size and shape": 0.149, "Longitude": 0.000},
    "Mean gap":    {"Satellites and planes": -0.016, "Inclination": 1.280, "Latitude": 1.106, "Orbit size and shape": 0.314, "Longitude": 0.000},
    "Maximum gap": {"Satellites and planes": -0.007, "Inclination": 1.492, "Latitude": 1.287, "Orbit size and shape": 0.396, "Longitude": 0.000},
}
std_drop = {
    "Coverage":    {"Satellites and planes": 0.042, "Inclination": 0.050, "Latitude": 0.033, "Orbit size and shape": 0.035, "Longitude": 0.0},
    "Mean gap":    {"Satellites and planes": 0.013, "Inclination": 0.180, "Latitude": 0.074, "Orbit size and shape": 0.079, "Longitude": 0.0},
    "Maximum gap": {"Satellites and planes": 0.004, "Inclination": 0.229, "Latitude": 0.082, "Orbit size and shape": 0.113, "Longitude": 0.0},
}
order = ["Inclination", "Latitude", "Orbit size and shape", "Satellites and planes", "Longitude"]
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
for a, (target, col) in zip(ax, [("Coverage", COLOR["walker"]), ("Mean gap", COLOR["molniya"]), ("Maximum gap", COLOR["rgt"])]):
    y = np.arange(len(order))[::-1]
    a.barh(y, [mean_drop[target][k] for k in order], xerr=[std_drop[target][k] for k in order],
           color=col, height=0.6, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    a.set_yticks(y); a.set_yticklabels(order); a.set_title(target, fontsize=8.5, color=INK)
    a.grid(axis="y", visible=False); a.axvline(0, color=INK2, lw=0.6); a.set_xlabel("Drop in $R^2$")
fig.tight_layout(w_pad=1.0)
save(fig, "importance")

# --- design_error: coverage error of every design against inclination and number of satellites
per_design = pd.read_csv(OUTDIR / "design_level.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
for fam in ["walker", "lfc", "rgt", "molniya"]:
    s = per_design[per_design.f == fam]
    ax[0].scatter(s.inc, s.pmae, s=13, marker=MARKER[fam], color=COLOR[fam], edgecolors="white",
                  linewidths=0.4, label=NAME[fam], zorder=3)
    ax[1].scatter(s["T"], s.pmae, s=13, marker=MARKER[fam], color=COLOR[fam], edgecolors="white",
                  linewidths=0.4, zorder=3)
ax[0].set_xlabel("Inclination (°)"); ax[1].set_xlabel("Satellites per design")
ax[0].set_ylabel("Coverage MAE of the design (pp)")
ax[0].legend(loc="upper right", fontsize=7.5, ncol=2, handletextpad=0.1, columnspacing=0.6)
fig.tight_layout(w_pad=1.0)
save(fig, "design_error")
print("ok")
