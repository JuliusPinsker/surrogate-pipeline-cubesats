# tests the surrogate on the 9 real constellations (never used for training)
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from common import load_data, load_tuning, add_physical_features, fit, RAW_FEATS, TARGETS, MU, RE

warnings.filterwarnings("ignore")
REAL_CSV = "coverage_benchmark.csv"   # labels, from build_real_benchmark.py
TLE_CSV = "9_satellite.csv"           # elements, from download_tles.py
J2 = 1.08262668e-3
EPOCH = pd.Timestamp("2026-05-25T00:00:00Z")    # start of the benchmark window

# half the nominal node spacing of the documented design: a larger gap between two sorted node
# angles starts a new plane. planet and spire have no nominal plane structure.
HALF_SPACING = {"Globalstar": 22.5, "GPS": 30.0, "Galileo": 60.0, "GLONASS": 60.0,
                "Iridium NEXT": 15.0, "OneWeb": 7.5, "Starlink Shell 1": 2.5}


def count_planes(tle):
    # node of every satellite moved to the start of the window with the J2 node rate, then the
    # sorted node angles are cut where the gap exceeds half the nominal spacing
    n = tle["mean_motion_rev_per_day"] * 2 * np.pi / 86400.0
    a = (MU / n ** 2) ** (1 / 3)
    p = a * (1 - tle["eccentricity"] ** 2)
    rate = -1.5 * n * J2 * (RE / p) ** 2 * np.cos(np.radians(tle["inclination_deg"]))
    dt = (EPOCH - pd.to_datetime(tle["tle_epoch_utc"])).dt.total_seconds()
    node = (tle["raan_deg"] + np.degrees(rate * dt)) % 360.0
    out = {}
    for name, s in node.groupby(tle["constellation"]):
        if name not in HALF_SPACING:
            continue
        r = np.sort(s.to_numpy())
        gaps = np.diff(np.r_[r, r[0] + 360.0])
        inside = gaps[gaps <= HALF_SPACING[name]].max()
        between = gaps[gaps > HALF_SPACING[name]].min()
        # sizes of the groups between two large gaps (circular); a single satellite between two
        # planes (spare or drifting) is not a plane of its own
        cut = np.where(gaps > HALF_SPACING[name])[0]
        sizes = np.diff(np.r_[cut, cut[0] + len(r)])
        out[name] = int((sizes >= 2).sum())
        # planes only count as resolved when the gaps between planes are clearly larger
        if between < 2.0 * inside:
            print(f"{name}: planes not resolved (largest gap inside {inside:.1f} deg, "
                  f"smallest gap between {between:.1f} deg), left empty")
            out[name] = np.nan
    return out


def main():
    df = load_data()
    tun = load_tuning()
    models = {t: fit(t, df, None, tun) for t in TARGETS}     # final models, all 500 designs

    real = pd.read_csv(REAL_CSV)
    planes = count_planes(pd.read_csv(TLE_CSV))
    print("planes from the node clustering:", planes)

    # map the real columns onto the training columns, group-specific ones stay empty
    X = pd.DataFrame(np.nan, index=real.index, columns=RAW_FEATS)
    X["cell_lat_deg"] = real["latitude"].values
    X["cell_lon_deg"] = real["longitude"].values
    X["altitude_km"] = real["mean_altitude_km"].values
    X["inclination_deg"] = real["mean_inclination_deg"].values
    X["total_sats"] = real["n_satellites"].values
    X["planes"] = real["constellation"].map(planes).astype(float).values
    X = add_physical_features(X)
    # add_physical_features fills a missing plane count with one plane (right for the Molniya designs);
    # for a real constellation whose planes could not be counted the count stays unknown instead
    unknown = X["planes"].isna()
    X.loc[unknown, ["n_planes", "sats_per_plane"]] = np.nan

    pred = {t: m.predict(X[feats]) for t, (m, feats) in models.items()}
    real["cov_pred"], real["mg_pred"], real["xg_pred"] = (pred[t] for t in TARGETS)
    real["planes_used"] = X["planes"].values
    real["n_planes_derived"] = X["n_planes"].values
    real.to_csv("results/benchmark_predictions.csv", index=False)

    # in range only if altitude, number of satellites and inclination are all inside the training ranges
    lo_alt, hi_alt = df["altitude_km"].min(), df["altitude_km"].max()
    lo_sat, hi_sat = df["total_sats"].min(), df["total_sats"].max()
    lo_inc, hi_inc = df["inclination_deg"].min(), df["inclination_deg"].max()
    print(f"training range: altitude {lo_alt:.0f}-{hi_alt:.0f} km | satellites {lo_sat:.0f}-{hi_sat:.0f} | "
          f"inclination {lo_inc:.1f}-{hi_inc:.1f} deg\n")

    print(f"{'constellation':18s}{'sats':>6s}{'planes':>7s}{'alt km':>8s}{'in range':>9s}"
          f"{'cov act':>9s}{'cov pred':>10s}{'cov MAE':>9s}{'r cov':>7s}{'mgap MAE':>10s}{'xgap MAE':>10s}")
    in_rng = []
    for name, g in real.groupby("constellation"):
        n, alt, inc = g["n_satellites"].iloc[0], g["mean_altitude_km"].iloc[0], g["mean_inclination_deg"].iloc[0]
        ok = (lo_alt <= alt <= hi_alt) and (lo_sat <= n <= hi_sat) and (lo_inc <= inc <= hi_inc)
        if ok:
            in_rng.append(name)
        r = np.corrcoef(g["coverage_pct"], g["cov_pred"])[0, 1] if g["coverage_pct"].std() > 0 else np.nan
        pl = g["planes_used"].iloc[0]
        print(f"{name:18s}{n:6d}{'-' if np.isnan(pl) else int(pl):>7}{alt:8.0f}{'yes' if ok else 'no':>9s}"
              f"{g['coverage_pct'].mean():9.1f}{g['cov_pred'].mean():10.1f}"
              f"{mean_absolute_error(g['coverage_pct'], g['cov_pred']):9.1f}{r:7.3f}"
              f"{mean_absolute_error(g['mean_gap_min'], g['mg_pred']):10.1f}"
              f"{mean_absolute_error(g['max_gap_min'], g['xg_pred']):10.1f}")

    # r2 only makes sense where the target actually varies
    print(f"\nin range: {in_rng}")
    sub = real[real["constellation"].isin(in_rng)]
    for col, p in [("coverage_pct", "cov_pred"), ("mean_gap_min", "mg_pred"), ("max_gap_min", "xg_pred")]:
        if sub[col].nunique() > 1:
            print(f"  {col:13s} R2 = {r2_score(sub[col], sub[p]):.3f}  MAE = {mean_absolute_error(sub[col], sub[p]):.2f}")
        else:
            print(f"  {col:13s} constant target, R2 not meaningful")


if __name__ == "__main__":
    main()
