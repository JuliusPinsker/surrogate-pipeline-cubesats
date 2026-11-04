# trains and validates the coverage surrogate, always split by design so no grid point leaks
# depth and feature representation come from tune.py (chosen inside the training folds)
import sys
import time
import warnings
import numpy as np
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, f1_score, recall_score
from common import (load_data, get_folds, load_tuning, config, make_model, XGB_FIXED,
                    TARGETS, GAP_TARGETS, WINDOW_MIN, SEED)

warnings.filterwarnings("ignore")

RF = dict(n_estimators=120, max_depth=18, max_samples=0.4, random_state=SEED, n_jobs=-1)
UNIT = {"coverage_pct": "pp", "mean_gap_min": "min", "max_gap_min": "min"}


def ms(v):
    return f"{np.mean(v):.3f} +/- {np.std(v):.3f}"


def accuracy(df, folds, tun):
    print("\n--- held-out designs (5-fold, nested choice of depth and representation) ---")
    for t in TARGETS:
        r2, mae, rf_r2, rf_mae = [], [], [], []
        for k, (tr, te) in enumerate(folds):
            feats, depth = config(t, k, tun)
            y = df[t].iloc[te].to_numpy()
            p = make_model(t, depth).fit(df[feats].iloc[tr], df[t].iloc[tr]).predict(df[feats].iloc[te])
            r2.append(r2_score(y, p))
            mae.append(mean_absolute_error(y, p))
            # reference: random forest on the same inputs, blanks filled with the training median,
            # for the gaps in the same two-stage form as the boosted model
            imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(df[feats].iloc[tr])
            Xtr, Xte = imp.transform(df[feats].iloc[tr]), imp.transform(df[feats].iloc[te])
            ytr = df[t].iloc[tr].to_numpy()
            if t in GAP_TARGETS:
                no_tr = np.isclose(ytr, WINDOW_MIN)
                clf = RandomForestClassifier(**RF).fit(Xtr, no_tr)
                reg = RandomForestRegressor(**RF).fit(Xtr[~no_tr], ytr[~no_tr])
                q = np.where(clf.predict(Xte).astype(bool), WINDOW_MIN, reg.predict(Xte))
            else:
                q = RandomForestRegressor(**RF).fit(Xtr, ytr).predict(Xte)
            rf_r2.append(r2_score(y, q))
            rf_mae.append(mean_absolute_error(y, q))
        print(f"{t:13s} xgboost R2 = {ms(r2)}  MAE = {np.mean(mae):.2f} {UNIT[t]} | "
              f"random forest R2 = {ms(rf_r2)}  MAE = {np.mean(rf_mae):.2f} {UNIT[t]}", flush=True)


def gap_forms(df, folds, tun):
    print("\n--- gap targets: single regressor vs two-stage model ---")
    print(f"window = {WINDOW_MIN:.0f} min | points with no access in the window: "
          f"{np.isclose(df['max_gap_min'], WINDOW_MIN).mean() * 100:.2f}%")
    for t in GAP_TARGETS:
        res = {"single": [], "two-stage": []}
        f1s, recs = [], []
        for k, (tr, te) in enumerate(folds):
            feats, depth = config(t, k, tun)
            Xtr, Xte = df[feats].iloc[tr], df[feats].iloc[te]
            ytr, yte = df[t].iloc[tr].to_numpy(), df[t].iloc[te].to_numpy()
            has_acc = ~np.isclose(df["max_gap_min"].iloc[te].to_numpy(), WINDOW_MIN)
            p = XGBRegressor(**XGB_FIXED, max_depth=depth).fit(Xtr, ytr).predict(Xte)
            res["single"].append((r2_score(yte, p), mean_absolute_error(yte, p),
                                  mean_absolute_error(yte[has_acc], p[has_acc])))
            # the classifier decides by itself at test time, no true labels are used
            p, no_acc = make_model(t, depth).fit(Xtr, ytr).predict(Xte, return_flag=True)
            res["two-stage"].append((r2_score(yte, p), mean_absolute_error(yte, p),
                                     mean_absolute_error(yte[has_acc], p[has_acc])))
            f1s.append(f1_score(~has_acc, no_acc))
            recs.append(recall_score(~has_acc, no_acc))
        for name, r in res.items():
            r = np.array(r)
            print(f"{t:13s} {name:10s} R2 = {ms(r[:, 0])} | MAE all points = {r[:, 1].mean():.0f} min | "
                  f"MAE points with access = {r[:, 2].mean():.0f} min")
        print(f"{t:13s} no-access classifier F1 = {ms(f1s)}  recall = {ms(recs)}", flush=True)


def leave_group_out(df, tun):
    print("\n--- leave one sampling group out (settings of the final model) ---")
    print(f"{'held out':10s}" + "".join(f"{t:>16s}" for t in TARGETS))
    for held in sorted(df["family"].unique()):
        tr, te = df[df["family"] != held], df[df["family"] == held]
        row = f"{held:10s}"
        for t in TARGETS:
            feats, depth = config(t, None, tun)
            p = make_model(t, depth).fit(tr[feats], tr[t]).predict(te[feats])
            row += f"   R2={r2_score(te[t], p):8.3f}"
        print(row, flush=True)
    print("note: the held-out group's own columns are empty in training, so this is\n"
          "      partly physical and partly feature extrapolation")


def runtime(df, tun):
    print("\n--- runtime ---")
    ids = df["design_id"].unique()[::5]          # 100 designs across all groups, used as the batch
    sub = df[df["design_id"].isin(ids)]
    # the timed models are the final models: settings of the final choice, trained on all 500 designs
    models = {}
    for t in TARGETS:
        feats, depth = config(t, None, tun)
        models[t] = (make_model(t, depth).fit(df[feats], df[t]), feats)

    def predict_all(block):
        for m, feats in models.values():
            m.predict(block[feats])

    def timed(block, reps):
        predict_all(block)                        # warm up
        t0 = time.perf_counter()
        for _ in range(reps):
            predict_all(block)
        return (time.perf_counter() - t0) / reps

    n_cells = int(df.groupby("design_id").size().iloc[0])
    one = timed(df.iloc[:n_cells], 10)
    batch = timed(sub, 3)
    per_design = batch / len(ids)
    print(f"surrogate, 1 design, all 3 metrics:  {one * 1000:.1f} ms")
    print(f"surrogate, batch of {len(ids)} designs:     {batch:.2f} s "
          f"({per_design * 1000:.1f} ms per design)")

    import generate_cells as g
    from skyfield.api import load as skload
    ts = skload.timescale()
    jds, frs, jd_ut1, ep, _ = g._time_arrays(ts)
    obs, up, ng, _, _ = g.build_grid()
    sims = []
    for fam in ["walker", "rgt", "molniya", "lfc"]:
        des = g.SAMPLERS[fam](g.BATCH[fam], g.RNG_SEED)[0]     # first design of each group
        t0 = time.perf_counter()
        g.compute_cell_labels(des, jds, frs, jd_ut1, ep, obs, up, ng)
        sims.append(time.perf_counter() - t0)
        print(f"simulator, {fam}_0000 ({des['total_sats']} satellites): {sims[-1]:.1f} s")
    med = float(np.median(sims))
    print(f"simulator, 1 design (median of 4 groups): {med:.1f} s")
    print(f"speed-up: ~{med / one:,.0f}x single, ~{med / per_design:,.0f}x batched")


def main():
    # pick one part with an argument: acc, gaps, lgo, bench (default: all)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    df = load_data()
    tun = load_tuning()
    print(f"{len(df):,} rows | {df['design_id'].nunique()} designs")
    folds = get_folds(df)
    if which in ("all", "acc"):
        accuracy(df, folds, tun)
    if which in ("all", "gaps"):
        gap_forms(df, folds, tun)
    if which in ("all", "lgo"):
        leave_group_out(df, tun)
    if which in ("all", "bench"):
        runtime(df, tun)


if __name__ == "__main__":
    main()
