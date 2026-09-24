# shared settings, features and the two-stage gap model used by all scripts
import numpy as np
import pandas as pd
from xgboost import XGBRegressor, XGBClassifier

DATA_CSV = "training_data1.csv"
SEED = 0
MU = 398600.4418   # earth gravitational parameter (km^3/s^2)
RE = 6378.137      # earth equatorial radius (km)

# xgboost settings picked from the tuning sweep
XGB = dict(n_estimators=400, max_depth=8, learning_rate=0.05, min_child_weight=5,
           reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8,
           tree_method="hist", random_state=SEED, n_jobs=-1)
CLF = dict(n_estimators=400, max_depth=8, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.8, tree_method="hist", random_state=SEED,
           n_jobs=-1, eval_metric="logloss")

TARGETS = ["coverage_pct", "mean_gap_min", "max_gap_min"]

# raw design parameters, blanks where a parameter doesn't apply to a family
RAW_FEATS = ["total_sats", "inclination_deg", "altitude_km", "planes", "phasing_F",
             "repeat_revs", "repeat_days", "raan_deg", "eccentricity", "argp_deg",
             "perigee_alt_km", "planes_No", "sats_per_plane_Nso", "phasing_Nc",
             "cell_lat_deg", "cell_lon_deg"]

# derived orbital features that exist for every family
ENG_FEATS = ["inclination_deg", "total_sats", "cell_lat_deg", "cell_lon_deg",
             "ecc_filled", "sma_km", "period_min", "perigee_alt_km",
             "apogee_alt_km", "n_planes", "sats_per_plane"]

# coverage works best on raw params, the gaps on derived features
FEATS = {"coverage_pct": RAW_FEATS, "mean_gap_min": ENG_FEATS, "max_gap_min": ENG_FEATS}


def a_from_revs_per_day(rpd):
    # semi-major axis (km) from revolutions per day
    n = rpd * 2 * np.pi / 86400.0
    return (MU / n ** 2) ** (1 / 3)


def add_physical_features(df):
    df = df.copy()
    e = df["eccentricity"].fillna(0.0).to_numpy()
    has_rep = df["repeat_revs"].notna().to_numpy()
    has_ecc = df["eccentricity"].notna().to_numpy()
    circ = ~has_rep & ~has_ecc

    # rgt: from repeat ratio, molniya: 12 h period, circular: from altitude
    a = np.empty(len(df))
    a[has_rep] = a_from_revs_per_day((df["repeat_revs"] / df["repeat_days"]).to_numpy()[has_rep])
    a[has_ecc & ~has_rep] = a_from_revs_per_day(2.0)
    a[circ] = RE + df["altitude_km"].to_numpy()[circ]

    df["sma_km"] = a
    df["period_min"] = 2 * np.pi * np.sqrt(a ** 3 / MU) / 60.0
    df["apogee_alt_km"] = a * (1 + e) - RE
    df["ecc_filled"] = e
    df["n_planes"] = df["planes"].fillna(df["planes_No"]).fillna(1)
    df["sats_per_plane"] = np.where(
        df["sats_per_plane_Nso"].notna(), df["sats_per_plane_Nso"],
        np.where(df["planes"].notna(), df["total_sats"] / df["planes"].replace(0, 1),
                 df["total_sats"])).astype(float)
    return df


def load_data(path=DATA_CSV):
    return add_physical_features(pd.read_csv(path))


class TwoStageGap:
    # classifier flags "no access in the whole window", regressor predicts the gap otherwise

    def __init__(self, window):
        self.window = window

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        no_acc = np.isclose(y, self.window)
        self.clf = XGBClassifier(**CLF).fit(X, no_acc.astype(int))
        self.reg = XGBRegressor(**XGB).fit(X[~no_acc], y[~no_acc])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        no_acc = self.clf.predict(X).astype(bool)
        return np.where(no_acc, self.window, self.reg.predict(X)), no_acc
