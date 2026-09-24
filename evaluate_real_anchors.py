# tests the surrogate on the 9 real constellations (never used for training)
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from common import load_data, add_physical_features, XGB, FEATS, RAW_FEATS, TwoStageGap

warnings.filterwarnings("ignore")
REAL_CSV = "coverage_benchmark.csv"   # from build_real_benchmark.py

df = load_data()
win = float(df["max_gap_min"].max())

# train on all synthetic designs
cov = XGBRegressor(**XGB).fit(df[FEATS["coverage_pct"]], df["coverage_pct"])
mg = XGBRegressor(**XGB).fit(df[FEATS["mean_gap_min"]], df["mean_gap_min"])
xg = TwoStageGap(win).fit(df[FEATS["max_gap_min"]], df["max_gap_min"])

# map the real columns onto the training columns, family specific ones stay empty
real = pd.read_csv(REAL_CSV)
X = pd.DataFrame(np.nan, index=real.index, columns=RAW_FEATS)
X["cell_lat_deg"] = real["latitude"].values
X["cell_lon_deg"] = real["longitude"].values
X["altitude_km"] = real["mean_altitude_km"].values
X["inclination_deg"] = real["mean_inclination_deg"].values
X["total_sats"] = real["n_satellites"].values
X = add_physical_features(X)

real["cov_pred"] = cov.predict(X[FEATS["coverage_pct"]])
real["mg_pred"] = mg.predict(X[FEATS["mean_gap_min"]])
real["xg_pred"], _ = xg.predict(X[FEATS["max_gap_min"]])

# a constellation counts as in-domain only if altitude, sats and inclination are all in the training range
lo_alt, hi_alt = df["altitude_km"].min(), df["altitude_km"].max()
lo_sat, hi_sat = df["total_sats"].min(), df["total_sats"].max()
lo_inc, hi_inc = df["inclination_deg"].min(), df["inclination_deg"].max()
print(f"training range: altitude {lo_alt:.0f}-{hi_alt:.0f} km | sats {lo_sat:.0f}-{hi_sat:.0f} | "
      f"inclination {lo_inc:.1f}-{hi_inc:.1f} deg\n")

print(f"{'constellation':18s}{'sats':>6s}{'alt km':>8s}{'in dom':>8s}"
      f"{'cov act':>9s}{'cov pred':>10s}{'cov MAE':>9s}{'mgap MAE':>10s}{'xgap MAE':>10s}")
in_dom = []
for name, g in real.groupby("constellation"):
    n, alt, inc = g["n_satellites"].iloc[0], g["mean_altitude_km"].iloc[0], g["mean_inclination_deg"].iloc[0]
    ok = (lo_alt <= alt <= hi_alt) and (lo_sat <= n <= hi_sat) and (lo_inc <= inc <= hi_inc)
    if ok:
        in_dom.append(name)
    print(f"{name:18s}{n:6d}{alt:8.0f}{'yes' if ok else 'no':>8s}"
          f"{g['coverage_pct'].mean():9.1f}{g['cov_pred'].mean():10.1f}"
          f"{mean_absolute_error(g['coverage_pct'], g['cov_pred']):9.1f}"
          f"{mean_absolute_error(g['mean_gap_min'], g['mg_pred']):10.1f}"
          f"{mean_absolute_error(g['max_gap_min'], g['xg_pred']):10.1f}")

# r2 only makes sense where the target actually varies
print(f"\nin-domain: {in_dom}")
sub = real[real["constellation"].isin(in_dom)]
for col, pred in [("coverage_pct", "cov_pred"), ("mean_gap_min", "mg_pred"), ("max_gap_min", "xg_pred")]:
    if sub[col].nunique() > 1:
        print(f"  {col:13s} R2 = {r2_score(sub[col], sub[pred]):.3f}  MAE = {mean_absolute_error(sub[col], sub[pred]):.2f}")
    else:
        print(f"  {col:13s} constant target, R2 not meaningful")
