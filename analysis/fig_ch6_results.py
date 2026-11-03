# Chapter 6 result figures: learning curve, design-level coverage and the external benchmark
# needs analysis/output/oof.npy from ch6_oof_predictions.py
import numpy as np
from plot_style import plt, save, OUTDIR, COLOR, MARKER, NAME, INK2, GRID
from common import load_data

# --- learning_curve: mean and std of R2 over 3 test sets (values from results/learning_curve.txt)
sizes = [50, 100, 200, 300, 400]
curves = {
    "Coverage":    ([0.714, 0.816, 0.852, 0.873, 0.886], [0.078, 0.012, 0.022, 0.018, 0.017], COLOR["walker"], "o"),
    "Maximum gap": ([0.428, 0.542, 0.666, 0.728, 0.803], [0.129, 0.032, 0.024, 0.038, 0.022], COLOR["rgt"], "^"),
    "Mean gap":    ([0.417, 0.527, 0.648, 0.716, 0.797], [0.127, 0.054, 0.027, 0.044, 0.028], COLOR["molniya"], "s"),
}
fig, a = plt.subplots(figsize=(5.2, 3.0))
for label, (mean, std, col, mk) in curves.items():
    a.errorbar(sizes, mean, yerr=std, color=col, marker=mk, ms=5, lw=1.6, capsize=2.5,
               elinewidth=0.9, mec="white", mew=0.6, label=label)
a.set_xlabel("Number of training designs"); a.set_ylabel("$R^2$ on the 100 test designs")
a.set_xticks(sizes); a.set_xlim(30, 420); a.set_ylim(0.25, 1.0)
a.legend(loc="lower right", fontsize=8)
save(fig, "learning_curve")

# --- design_coverage: labelled vs out-of-fold predicted mean coverage, one dot per design
df = load_data()
oof = np.load(OUTDIR / "oof.npy")                              # row 0 = coverage predictions
per_design = df.assign(p=oof[0]).groupby("design_id").agg(
    y=("coverage_pct", "mean"), p=("p", "mean"), f=("family", "first"))
fig, a = plt.subplots(figsize=(4.2, 3.9))
a.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls="--", zorder=1)   # perfect agreement
for fam in ["walker", "lfc", "rgt", "molniya"]:
    s = per_design[per_design.f == fam]
    a.scatter(s.y, s.p, s=16, marker=MARKER[fam], color=COLOR[fam], edgecolors="white",
              linewidths=0.5, label=f"{NAME[fam]} ({len(s)})", zorder=3)
a.set_xlim(0, 102); a.set_ylim(0, 102); a.set_aspect("equal")
a.set_xlabel("Labelled mean coverage of the design (%)"); a.set_ylabel("Predicted mean coverage (%)")
a.legend(loc="upper left", fontsize=8, handletextpad=0.2)
save(fig, "design_coverage")

# --- benchmark_coverage: labelled vs predicted coverage of the 9 real constellations (results/real_anchors.txt)
names = ["Globalstar", "Iridium NEXT", "OneWeb", "Starlink Shell 1", "Planet", "Spire", "GPS", "Galileo", "GLONASS"]
labelled = {"GLONASS": 100.0, "GPS": 100.0, "Galileo": 100.0, "Globalstar": 94.1, "Iridium NEXT": 100.0,
            "OneWeb": 100.0, "Planet": 53.9, "Spire": 72.3, "Starlink Shell 1": 88.6}
predicted = {"GLONASS": 93.9, "GPS": 96.4, "Galileo": 94.9, "Globalstar": 85.6, "Iridium NEXT": 84.2,
             "OneWeb": 94.4, "Planet": 65.7, "Spire": 69.8, "Starlink Shell 1": 66.7}
fig, a = plt.subplots(figsize=(5.4, 3.2))
y = np.arange(len(names))[::-1]
for yi, nm in zip(y, names):
    a.plot([labelled[nm], predicted[nm]], [yi, yi], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
a.scatter([labelled[n] for n in names], y, s=34, marker="o", color=COLOR["walker"],
          edgecolors="white", linewidths=0.6, zorder=3, label="Labelled")
a.scatter([predicted[n] for n in names], y, s=34, marker="D", color=COLOR["rgt"],
          edgecolors="white", linewidths=0.6, zorder=3, label="Predicted")
a.set_yticks(y); a.set_yticklabels([nm + (" (in range)" if nm == "Globalstar" else "") for nm in names])
a.grid(axis="y", visible=False)
a.set_xlabel("Mean coverage over the 1938 grid points (%)"); a.set_xlim(45, 103)
a.axhline(y[0] - 0.5, color=INK2, lw=0.6, ls=":")               # separates the in-range constellation
a.legend(loc="lower left", fontsize=8, ncol=2, bbox_to_anchor=(0, 1.0))
save(fig, "benchmark_coverage")
print("ok")
