import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# grouped permutation importance on the test folds: the design parameters of a group of inputs are
# exchanged between designs of the same sampling group, the grid coordinates between rows; derived
# features are then recomputed, so both representations see a consistent permuted design
# needs the fold models from ch6_oof_predictions.py
import pickle, warnings, numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from common import load_data, add_physical_features, get_folds, TARGETS
warnings.filterwarnings("ignore")

SETS = {"constellation size and planes": ["total_sats", "planes", "phasing_F", "planes_No",
                                          "sats_per_plane_Nso", "phasing_Nc"],
        "orbit size and shape": ["altitude_km", "repeat_revs", "repeat_days", "eccentricity", "perigee_alt_km"],
        "inclination": ["inclination_deg"],
        "node and argument of perigee": ["raan_deg", "argp_deg"],
        "target point": ["target_lat_deg", "target_lon_deg"],
        "latitude": ["cell_lat_deg"],
        "longitude": ["cell_lon_deg"]}
DERIVED = ["sma_km", "period_min", "apogee_alt_km", "ecc_filled", "n_planes", "sats_per_plane",
           "target_dlon_deg", "target_dlat_deg"]


def permute(T, cols, rng):
    X = T.drop(columns=DERIVED).copy()
    if cols[0].startswith("cell_"):
        X[cols[0]] = rng.permutation(X[cols[0]].to_numpy())
    else:
        for _, s in X.groupby("family"):
            ids = s.design_id.unique()
            perm = dict(zip(ids, rng.permutation(ids)))
            first = s.groupby("design_id")[cols].first()
            X.loc[s.index, cols] = first.loc[s.design_id.map(perm).to_numpy()].to_numpy()
    return add_physical_features(X)


if __name__ == "__main__":
    df = load_data()
    rows = []
    for k, (tr, te) in enumerate(get_folds(df)):
        models = pickle.load(open(OUTDIR / f"models_fold{k}.pkl", "rb"))
        rng = np.random.default_rng(300 + k)
        T = df.iloc[te]
        perms = {name: permute(T, cols, rng) for name, cols in SETS.items()}
        for t in TARGETS:
            m, feats = models[t]
            y = T[t].to_numpy(); p0 = m.predict(T[feats])
            r0, a0 = r2_score(y, p0), mean_absolute_error(y, p0)
            for name, X in perms.items():
                p = m.predict(X[feats])
                rows.append(dict(target=t, fold=k, inputs=name, base_r2=r0, base_mae=a0,
                                 d_r2=r0 - r2_score(y, p), d_mae=mean_absolute_error(y, p) - a0))
        print("fold", k, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUTDIR / "permutation_grouped.csv", index=False)
    for t in TARGETS:
        s = R[R.target == t]
        print(f"\n{t} baseline R2 {s.base_r2.mean():.3f} MAE {s.base_mae.mean():.2f}")
        agg = s.groupby("inputs").agg(dr2=("d_r2", "mean"), dr2_sd=("d_r2", "std"), dmae=("d_mae", "mean"))
        for name, r in agg.sort_values("dr2", ascending=False).iterrows():
            print(f"  {name:32s} dR2 {r.dr2:7.3f} +/- {r.dr2_sd:.3f}   dMAE {r.dmae:9.2f}")
