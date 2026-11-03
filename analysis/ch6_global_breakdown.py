import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
# details of the global grid (Section 6.10), from results/global_grid_predictions.csv
# written by global_generalisation.py: coverage error by sampling group in the parts outside the
# training region, the southern hemisphere by band of latitude, and the labelled and predicted
# coverage between 35 and 72 degrees in both hemispheres
import numpy as np, pandas as pd
from common import WINDOW_MIN
p = pd.read_csv("results/global_grid_predictions.csv")
p["err"] = (p.coverage_pct_pred - p.coverage_pct).abs()
p["signed"] = p.coverage_pct_pred - p.coverage_pct
p["no_access"] = np.isclose(p.max_gap_min, WINDOW_MIN)
pd.set_option("display.width", 200)
agg = dict(points=("err", "size"), mae=("err", "mean"), mean_signed=("signed", "mean"),
           labelled=("coverage_pct", "mean"), predicted=("coverage_pct_pred", "mean"), no_access=("no_access", "mean"))

print("coverage by part of the grid and sampling group (pp; no_access as a share)")
print(p.groupby(["band", "family"]).agg(**agg).round(3).to_string())

s = p[p.band.str.startswith("5")].copy()
s["lat_band"] = pd.cut(s.cell_lat_deg, [-90, -72.5, -34.5, 0], labels=["south of 72 S", "35 to 72 S", "0 to 35 S"])
print("\nsouthern hemisphere by band of latitude")
print(s.groupby("lat_band", observed=True).agg(**agg).round(3).to_string())

print("\nlabelled and predicted coverage between 35 and 72 degrees, both hemispheres (%)")
north = p[(p.cell_lat_deg >= 35) & (p.cell_lat_deg <= 72)]
south = p[(p.cell_lat_deg <= -35) & (p.cell_lat_deg >= -72)]
out = pd.DataFrame({"north_labelled": north.groupby("family").coverage_pct.mean(),
                    "north_predicted": north.groupby("family").coverage_pct_pred.mean(),
                    "south_labelled": south.groupby("family").coverage_pct.mean(),
                    "south_predicted": south.groupby("family").coverage_pct_pred.mean()})
print(out.round(2).to_string())
