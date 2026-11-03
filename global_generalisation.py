# WP5: does the surrogate trained on the european grid carry over to other regions?
# fresh designs (not in the training data) are labelled on a global 5 deg grid with the same
# pipeline and compared with the predictions of the final models, split into latitude bands
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
import generate_cells as g
from skyfield.api import load
from common import load_data, load_tuning, add_physical_features, fit, TARGETS

warnings.filterwarnings("ignore")
N_PER_GROUP = 5
SEED_NEW = 2026          # differs from the seed of the training designs (42)
OUT_CSV = "results/global_grid_labels.csv"


def label_global(designs):
    # the same labelling pipeline, only the grid is replaced by a global one
    g.REGION = dict(lat_min=-85.0, lat_max=85.0, lon_min=-180.0, lon_max=175.0)
    g.GRID_RES_DEG = 5.0
    ts = load.timescale()
    jds, frs, jd_ut1, ep, _ = g._time_arrays(ts)
    obs, up, ng, lat, lon = g.build_grid()
    rows = []
    for des in designs:
        cov, mg, xg = g.compute_cell_labels(des, jds, frs, jd_ut1, ep, obs, up, ng)
        base = {k: v for k, v in des.items() if k != "sats"}
        rows.append(pd.DataFrame({**{k: [v] * ng for k, v in base.items()},
                                  "cell_lat_deg": lat, "cell_lon_deg": lon,
                                  "coverage_pct": cov, "mean_gap_min": mg, "max_gap_min": xg}))
        print(f"labelled {des['design_id']} ({des['total_sats']} satellites)", flush=True)
    return pd.concat(rows, ignore_index=True)


def band(lat, lon):
    europe_lon = (lon >= -10) & (lon <= 40)
    return np.select(
        [(lat >= 35) & (lat <= 72) & europe_lon, (lat >= 35) & (lat <= 72),
         (lat > 72), (lat >= 0) & (lat < 35), (lat < 0)],
        ["1 training region", "2 same latitudes, other longitudes", "3 north of 72 N",
         "4 0 to 35 N", "5 southern hemisphere"], "other")


def main():
    designs = []
    for fam, sampler in g.SAMPLERS.items():           # sampled before the grid is changed
        for i, des in enumerate(sampler(N_PER_GROUP, SEED_NEW)):
            des["design_id"] = f"global_{fam}_{i}"
            designs.append(des)
    lab = label_global(designs)
    lab.to_csv(OUT_CSV, index=False)

    df = load_data()
    tun = load_tuning()
    X = add_physical_features(lab.reindex(columns=sorted(set(lab.columns) | set(df.columns))))
    X["band"] = band(X["cell_lat_deg"].to_numpy(), X["cell_lon_deg"].to_numpy())
    for t in TARGETS:
        m, feats = fit(t, df, None, tun)
        X[t + "_pred"] = m.predict(X[feats])
    X.to_csv("results/global_grid_predictions.csv", index=False)

    print(f"\n{len(designs)} new designs, {X['cell_lat_deg'].nunique()} x {X['cell_lon_deg'].nunique()} grid points")
    for t in TARGETS:
        print(f"\n{t}")
        for b, s in X.groupby("band"):
            r2 = r2_score(s[t], s[t + "_pred"]) if s[t].nunique() > 1 else np.nan
            print(f"  {b:38s} points {len(s):6d}  R2 {r2:8.3f}  MAE {mean_absolute_error(s[t], s[t + '_pred']):9.2f}")


if __name__ == "__main__":
    main()
