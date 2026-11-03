# Chapter 6 figure: distribution of the out-of-fold coverage errors per sampling group
# needs analysis/output/oof.npy from ch6_oof_predictions.py
import numpy as np
from plot_style import plt, save, din461, OUTDIR, COLOR, NAME, INK2, FULL, CM
from common import load_data

df = load_data()
oof = np.load(OUTDIR / "oof.npy")
err = oof[0] - df.coverage_pct.values                    # predicted minus labelled, in pp
fam = df.family.values
n_cells = int(df.groupby("design_id").size().iloc[0])
print(f"coverage MAE of these predictions: {np.abs(err).mean():.2f} pp")

bins = np.arange(-60, 61, 2)                             # 2 pp bins
fig, axs = plt.subplots(2, 2, figsize=(FULL, 9.0 * CM), sharex=True)
tops = []
for a, group in zip(axs.ravel(), ["walker", "lfc", "rgt", "molniya"]):
    x = err[fam == group]
    counts, _ = np.histogram(np.clip(x, -59.999, 59.999), bins=bins)    # errors beyond 60 pp go into the outer bins
    share = 100 * counts / len(x)
    tops.append(share.max())
    a.bar(bins[:-1] + 1, share, width=2, color=COLOR[group], edgecolor="white", linewidth=0.3)
    a.axvline(0, color=INK2, lw=0.8, ls="--")
    a.set_title(f"{NAME[group]} ({int((fam == group).sum() / n_cells)} designs)", loc="left")
    a.set_xlim(-62, 62)
for a, top in zip(axs.ravel(), tops):
    step = 10 if top > 30 else 5 if top > 12 else 2
    yt = np.arange(0, top * 1.1 + step, step)
    a.set_ylim(0, yt[-1])
    din461(a, "y", "Share of points", "%", yt)
for a in axs[1]:
    din461(a, "x", "Predicted minus labelled coverage", "pp", range(-60, 61, 20))
save(fig, "coverage_error_hist")
print("share of errors beyond 60 pp:", (np.abs(err) > 60).mean())
