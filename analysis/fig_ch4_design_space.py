# Chapter 4 figures: the 500 sampled designs and the westward shift of the RGT ground tracks
import numpy as np
import pandas as pd
from skyfield.api import load
from plot_style import plt, save, OUTDIR, COLOR, MARKER, NAME, INK
import generate_cells as g

# one row per design; RGT designs get their altitude from the repeat ratio
designs = pd.read_csv("training_data2.csv").drop_duplicates("design_id").copy()
rgt = designs.family == "rgt"
designs.loc[rgt, "altitude_km"] = g.a_from_revs_per_day(
    designs.loc[rgt, "repeat_revs"] / designs.loc[rgt, "repeat_days"]) - g.AE

# --- design_space: (a) altitude vs inclination of the circular designs, (b) satellites per design
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
for fam in ["walker", "lfc", "rgt"]:
    s = designs[designs.family == fam]
    a.scatter(s.altitude_km, s.inclination_deg, s=20, marker=MARKER[fam], color=COLOR[fam],
              edgecolors="white", linewidths=0.6, label=f"{NAME[fam]} ({len(s)})", zorder=3)
a.set_xlabel("Altitude (km)"); a.set_ylabel("Inclination (°)")
a.set_xlim(350, 1550); a.set_ylim(36, 104); a.set_yticks(range(40, 101, 10))
a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, fontsize=8, handletextpad=0.2, columnspacing=1.2)
a.text(-0.16, 1.12, "(a)", transform=a.transAxes, fontsize=9, color=INK, fontweight="bold")

jitter = np.random.default_rng(1)                 # small vertical spread so points don't overlap
order = ["walker", "lfc", "rgt", "molniya"]
for row, fam in enumerate(order):
    s = designs[designs.family == fam]
    b.scatter(s.total_sats, row + jitter.uniform(-0.27, 0.27, len(s)), s=14, marker=MARKER[fam],
              color=COLOR[fam], edgecolors="white", linewidths=0.5, zorder=3)
b.set_yticks(range(4)); b.set_yticklabels([NAME[f] for f in order])
b.set_ylim(3.6, -0.6); b.set_xlim(0, 63); b.set_xticks(range(0, 61, 10))
b.set_xlabel("Satellites per design"); b.grid(axis="y", visible=False)
b.text(-0.24, 1.12, "(b)", transform=b.transAxes, fontsize=9, color=INK, fontweight="bold")
fig.tight_layout(w_pad=2.0)
save(fig, "design_space")

# --- rgt_shift: longitude of the ascending node before and after one nominal repeat cycle
ts = load.timescale()
rgt_designs = g.SAMPLERS["rgt"](156, g.RNG_SEED)[:130]      # same 130 designs as in the dataset


def node_longitudes(elements, days, step=10):
    # propagates one satellite at a 10 s step and returns the longitude of every northward equator crossing
    g.WINDOW_DAYS, g.TIMESTEP_S = days, step
    jds, frs, jd_ut1, epoch_days, _ = g._time_arrays(ts)
    r = g.propagate_ecef({"sats": [elements]}, jds, frs, jd_ut1, epoch_days)[0]
    z = r[2]
    i = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
    f = -z[i] / (z[i + 1] - z[i])                              # linear interpolation to z = 0
    x = r[0][i] + f * (r[0][i + 1] - r[0][i])
    y = r[1][i] + f * (r[1][i + 1] - r[1][i])
    return np.degrees(np.arctan2(y, x))


rows = []
for des in rgt_designs:
    revs, days = des["repeat_revs"], des["repeat_days"]
    lon = node_longitudes(des["sats"][0], days + 1)
    west = -((lon[revs] - lon[0] + 180) % 360 - 180)            # positive = moved west
    rows.append((revs, days, des["inclination_deg"], west))
shift = pd.DataFrame(rows, columns=["revs", "days", "inc", "west"])
shift.to_csv(OUTDIR / "rgt_shift.csv", index=False)
print(shift.groupby(["revs", "days"]).west.agg(["count", "min", "max"]).round(2))

fig, ax = plt.subplots(figsize=(5.0, 2.9))
series = [((14, 1), "14 revolutions in 1 day", "o", "#34677D"), ((15, 1), "15 revolutions in 1 day", "s", "#6C8CC7"),
          ((29, 2), "29 revolutions in 2 days", "^", "#F5821F"), ((43, 3), "43 revolutions in 3 days", "D", "#6A8A22")]
for (rv, dy), label, mk, col in series:
    s = shift[(shift.revs == rv) & (shift.days == dy)]
    ax.scatter(s.inc, s.west, s=20, marker=mk, color=col, edgecolors="white", linewidths=0.6, label=label, zorder=3)
ax.set_xlabel("Inclination (°)"); ax.set_ylabel("Westward shift per repeat cycle (°)")
ax.set_xlim(38, 102); ax.set_ylim(0, 18); ax.set_xticks(range(40, 101, 10)); ax.set_yticks(range(0, 19, 3))
ax.legend(loc="upper right", fontsize=8, handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout()
save(fig, "rgt_shift")
