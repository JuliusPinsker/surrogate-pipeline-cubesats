# Chapter 6 figure: distribution of the out-of-fold coverage errors per sampling group
# needs analysis/output/oof.npy from ch6_oof_predictions.py
import numpy as np
from plot_style import plt, save, OUTDIR, COLOR, NAME, INK, INK2
from common import load_data

df = load_data()
oof = np.load(OUTDIR / "oof.npy")
err = oof[0] - df.coverage_pct.values                    # predicted minus labelled, in pp
fam = df.family.values
assert abs(np.abs(err).mean() - 6.55) < 0.005            # same predictions as reported in the thesis

bins = np.arange(-60, 61, 2)                             # 2 pp bins
fig, axs = plt.subplots(2, 2, figsize=(6.0, 3.8), sharex=True)
for a, group in zip(axs.ravel(), ["walker", "lfc", "rgt", "molniya"]):
    x = err[fam == group]
    counts, _ = np.histogram(np.clip(x, -59.999, 59.999), bins=bins)    # outliers go into the outer bins
    a.bar(bins[:-1] + 1, 100 * counts / len(x), width=2, color=COLOR[group], edgecolor="white", linewidth=0.3)
    a.axvline(0, color=INK2, lw=0.8, ls="--")
    a.set_title(f"{NAME[group]} ({int((fam == group).sum() / 1938)} designs)", fontsize=8.5, color=INK)
    a.set_xlim(-60, 60)
for a in axs[1]:
    a.set_xlabel("Predicted minus labelled coverage (pp)")
for a in axs[:, 0]:
    a.set_ylabel("Share of points (%)")
fig.tight_layout()
save(fig, "coverage_error_hist", dpi=150)
print("share of errors beyond 60 pp:", (np.abs(err) > 60).mean())
