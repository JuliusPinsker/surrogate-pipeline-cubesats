# shared settings, features, folds and models used by all scripts
import json
import os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor, XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold

DATA_CSV = "training_data2.csv"
TUNING_JSON = os.path.join("results", "tuning.json")
SEED = 0
N_SPLITS = 5
MU = 398600.4418   # earth gravitational parameter (km^3/s^2)
RE = 6378.137      # earth equatorial radius (km)
WINDOW_MIN = 43200.0   # analysis window, 30 days in minutes

TARGETS = ["coverage_pct", "mean_gap_min", "max_gap_min"]
GAP_TARGETS = ["mean_gap_min", "max_gap_min"]

# raw design parameters, blanks where a parameter doesn't apply to a group
RAW_FEATS = ["total_sats", "inclination_deg", "altitude_km", "planes", "phasing_F",
             "repeat_revs", "repeat_days", "raan_deg", "eccentricity", "argp_deg",
             "perigee_alt_km", "planes_No", "sats_per_plane_Nso", "phasing_Nc",
             "target_lat_deg", "target_lon_deg", "cell_lat_deg", "cell_lon_deg"]

# derived orbital features that exist for every group, plus the position of the grid point
# relative to the target the design is aimed at (blank for groups without a target)
ENG_FEATS = ["inclination_deg", "total_sats", "cell_lat_deg", "cell_lon_deg",
             "ecc_filled", "sma_km", "period_min", "perigee_alt_km",
             "apogee_alt_km", "n_planes", "sats_per_plane",
             "target_dlat_deg", "target_dlon_deg"]

REPRESENTATIONS = {"raw": RAW_FEATS, "derived": ENG_FEATS}

# fixed xgboost settings; depth and feature representation are chosen per target by tune.py
XGB_FIXED = dict(n_estimators=400, learning_rate=0.05, min_child_weight=5, reg_lambda=5.0,
                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                 random_state=SEED, n_jobs=-1)
GRID = [dict(representation=r, max_depth=d) for r in ("raw", "derived") for d in (1, 2, 3, 4, 6, 8, 10)]


def add_physical_features(df):
    df = df.copy()
    e = df["eccentricity"].fillna(0.0).to_numpy()
    has_ecc = df["eccentricity"].notna().to_numpy()

    # elliptical (molniya): from perigee altitude and eccentricity, circular: from altitude
    a = np.where(has_ecc, (df["perigee_alt_km"].to_numpy() + RE) / (1.0 - e),
                 RE + df["altitude_km"].to_numpy())

    df["sma_km"] = a
    df["period_min"] = 2 * np.pi * np.sqrt(a ** 3 / MU) / 60.0
    df["apogee_alt_km"] = a * (1 + e) - RE
    df["ecc_filled"] = e
    df["n_planes"] = df["planes"].fillna(df["planes_No"]).fillna(1)
    df["sats_per_plane"] = (df["total_sats"] / df["n_planes"]).astype(float)
    # signed longitude difference wrapped to -180..180, latitude difference
    df["target_dlon_deg"] = (df["cell_lon_deg"] - df["target_lon_deg"] + 180.0) % 360.0 - 180.0
    df["target_dlat_deg"] = df["cell_lat_deg"] - df["target_lat_deg"]
    return df


def load_data(path=DATA_CSV):
    return add_physical_features(pd.read_csv(path))


def get_folds(df):
    # five folds, every design in exactly one test fold, stratified by sampling group
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(sgkf.split(df, df["family"], groups=df["design_id"]))


class TwoStageGap:
    # classifier flags "no access in the whole window", regressor predicts the gap otherwise

    def __init__(self, window=WINDOW_MIN, max_depth=8):
        self.window = window
        self.max_depth = max_depth

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        no_acc = np.isclose(y, self.window)
        self.clf = XGBClassifier(**XGB_FIXED, max_depth=self.max_depth,
                                 eval_metric="logloss").fit(X, no_acc.astype(int))
        self.reg = XGBRegressor(**XGB_FIXED, max_depth=self.max_depth).fit(X[~no_acc], y[~no_acc])
        return self

    def predict(self, X, return_flag=False):
        X = np.asarray(X, dtype=float)
        no_acc = self.clf.predict(X).astype(bool)
        p = np.where(no_acc, self.window, self.reg.predict(X))
        return (p, no_acc) if return_flag else p


def make_model(target, max_depth):
    # coverage: one regressor; both gaps: two-stage, since both equal the window where there is no access
    if target in GAP_TARGETS:
        return TwoStageGap(WINDOW_MIN, max_depth)
    return XGBRegressor(**XGB_FIXED, max_depth=max_depth)


def load_tuning(path=TUNING_JSON):
    with open(path) as fh:
        return json.load(fh)


def config(target, fold=None, tuning=None):
    # chosen settings for one target: per outer fold (fold=k) or for the final model (fold=None)
    tuning = tuning or load_tuning()
    c = tuning[target]["final"] if fold is None else tuning[target]["folds"][str(fold)]
    return REPRESENTATIONS[c["representation"]], c["max_depth"]


def fit(target, df_train, fold=None, tuning=None):
    feats, depth = config(target, fold, tuning)
    return make_model(target, depth).fit(df_train[feats], df_train[target]), feats
