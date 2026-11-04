# Chapter 4 figures: the 500 designs (design_space) and the closure of the repeat ground tracks
# at each step of the construction (rgt_shift)
import numpy as np
import pandas as pd
from plot_style import plt, save, din461, COLOR, MARKER, NAME, INK, FULL, HALF, CM
import generate_cells as g

designs = pd.read_csv("training_data2.csv").drop_duplicates("design_id").copy()

# --- design_space: (a) altitude vs inclination of the circular designs, (b) satellites per design
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 7.0 * CM), gridspec_kw={"width_ratios": [1.25, 1]})
for fam in ["walker", "lfc", "rgt"]:
    s = designs[designs.family == fam]
    a.scatter(s.altitude_km, s.inclination_deg, s=14, marker=MARKER[fam], color=COLOR[fam],
              edgecolors="white", linewidths=0.4, label=f"{NAME[fam]} ({len(s)})", zorder=3)
a.set_xlim(350, 1650)
a.set_ylim(36, 104)
din461(a, "x", "Altitude", "km", range(400, 1601, 200))
din461(a, "y", "Inclination", "°", range(40, 101, 10))
a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.6,
         fontsize=8, borderaxespad=0.2)
a.set_title("(a)", loc="left", fontweight="bold", pad=4)

jitter = np.random.default_rng(1)                 # small vertical spread so points do not overlap
order = ["walker", "lfc", "rgt", "molniya"]
for row, fam in enumerate(order):
    s = designs[designs.family == fam]
    b.scatter(s.total_sats, row + jitter.uniform(-0.27, 0.27, len(s)), s=10, marker=MARKER[fam],
              color=COLOR[fam], edgecolors="white", linewidths=0.4, zorder=3)
b.set_yticks(range(4), [NAME[f] for f in order])
b.set_ylim(3.6, -0.6)
b.set_xlim(0, 72)
din461(b, "x", "Satellites per design", "", range(0, 71, 10))
b.grid(axis="y", visible=False)
b.set_title("(b)", loc="left", fontweight="bold")
save(fig, "design_space")

# --- rgt_shift: shift of the ascending equator crossing after one repeat cycle, four variants
rgt = designs[designs.family == "rgt"].sort_values("design_id")
rows = []
for _, d in rgt.iterrows():
    revs, days, inc = int(d.repeat_revs), int(d.repeat_days), d.inclination_deg
    a2 = g.a_from_revs_per_day(revs / days)                       # two-body, as in the first draft
    s_two = g._node_lon_drift(g.mean_motion_rad_min(a2), inc, revs, days)
    aj = g.a_repeat_j2(revs, days, inc)                           # J2 repeat condition
    s_j2 = g._node_lon_drift(np.sqrt(g.MU72 / aj ** 3) * 60.0, inc, revs, days)
    s_koz = g._node_lon_drift(g._kozai_input(np.sqrt(g.MU72 / aj ** 3) * 60.0, inc), inc, revs, days)
    rows.append(dict(inc=inc, two_body=s_two, j2=s_j2, j2_kozai=s_koz, final=d.closure_residual_deg))
R = pd.DataFrame(rows)
R.to_csv("analysis/output/rgt_shift.csv", index=False)
for c in ["two_body", "j2", "j2_kozai", "final"]:
    print(f"{c:9s} |shift per cycle| {R[c].abs().min():.2e} to {R[c].abs().max():.2e} deg")

# black and greys for the intermediate steps (colours that code nothing else in the thesis), the final
# construction in the RGT green, since every point is a repeat-ground-track design; markers as a second cue
GREENS = ["#1A1A1A", "#555555", "#B0B9BF", "#97C139"]
LABELS = {"two_body": "two-body relation", "j2": "repeat condition with $J_2$",
          "j2_kozai": "with conversion of the mean motion", "final": "after the iteration"}
MK = {"two_body": "o", "j2": "s", "j2_kozai": "^", "final": "D"}
fig, ax = plt.subplots(figsize=(FULL * 0.8, 7.0 * CM))
for c, col in zip(LABELS, GREENS):
    ax.scatter(R.inc, R[c].abs().clip(lower=1e-7), s=10, marker=MK[c], color=col, label=LABELS[c], zorder=3)
ax.set_yscale("log")
ax.set_ylim(3e-8, 300)
ax.set_xlim(37, 103)
din461(ax, "x", "Inclination", "°", range(40, 101, 10))
ticks = [1e-6, 1e-4, 1e-2, 1, 100]
labels = ["$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "°", "$10^{2}$"]    # unit at the second-to-last tick
ax.set_yticks(ticks, labels)
ax.minorticks_off()
ax.set_ylabel("Shift per repeat cycle  →")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
save(fig, "rgt_shift")
