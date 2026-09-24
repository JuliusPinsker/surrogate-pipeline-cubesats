# checks how much the labels change when the time step goes from 2 min to 1 min to 30 s
import numpy as np
from skyfield.api import load
import generate_cells as g

ts = load.timescale()

# coarse grid and shorter window so it runs fast, we only compare step sizes here
g.GRID_RES_DEG = 5.0
g.WINDOW_DAYS = 10
obs, up, ng, _, _ = g.build_grid()
STEPS = [120, 60, 30]
print(f"grid cells = {ng}, window = {g.WINDOW_DAYS} days")

for fam in ["walker", "rgt", "molniya", "lfc"]:
    des = g.SAMPLERS[fam](1, g.RNG_SEED)[0]
    res = {}
    for step in STEPS:
        g.TIMESTEP_S = step
        jds, frs, jd_ut1, ep, _ = g._time_arrays(ts)
        cov, mgap, xgap = g.compute_cell_labels(des, jds, frs, jd_ut1, ep, obs, up, ng)
        res[step] = (cov.mean(), mgap.mean(), xgap.max())

    print(f"\n{fam} ({des['total_sats']} sats)")
    print(f"  {'step':>5s} {'coverage %':>11s} {'mean gap':>10s} {'max gap':>9s}")
    for step in STEPS:
        c, m, x = res[step]
        print(f"  {step:>4d}s {c:11.3f} {m:10.2f} {x:9.1f}")
    b, f = res[STEPS[0]], res[STEPS[-1]]
    print(f"  change 2 min -> 30 s: coverage {f[0]-b[0]:+.3f} pp, "
          f"mean gap {f[1]-b[1]:+.2f} min, max gap {f[2]-b[2]:+.1f} min")
