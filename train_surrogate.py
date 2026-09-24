# trains and validates the coverage surrogate, always split by design so no cell leaks
import sys
import time
import warnings
import numpy as np
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, f1_score
from common import load_data, XGB, FEATS, TARGETS, TwoStageGap, SEED

warnings.filterwarnings("ignore")

N_SPLITS = 5
RF_ALL_FOLDS = True    # random forest on every fold (slow), False = first fold only
RF = dict(n_estimators=120, max_depth=18, max_samples=0.4, random_state=SEED, n_jobs=-1)


def get_folds(df):
    # stratify by family, group by design
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(sgkf.split(df, df["family"], groups=df["design_id"]))


def ms(v):
    return f"{np.mean(v):.3f} +/- {np.std(v):.3f}"


def accuracy(df, folds):
    print(f"\n--- held-out designs ({N_SPLITS}-fold) ---")
    for t in ["coverage_pct", "mean_gap_min"]:
        f = FEATS[t]
        r2, mae, rf_r2 = [], [], []
        for k, (tr, te) in enumerate(folds):
            y = df[t].iloc[te]
            p = XGBRegressor(**XGB).fit(df[f].iloc[tr], df[t].iloc[tr]).predict(df[f].iloc[te])
            r2.append(r2_score(y, p))
            mae.append(mean_absolute_error(y, p))
            if RF_ALL_FOLDS or k == 0:
                # random forest can't take blanks, so fill with the median
                imp = SimpleImputer(strategy="median").fit(df[f].iloc[tr])
                rf = RandomForestRegressor(**RF).fit(imp.transform(df[f].iloc[tr]), df[t].iloc[tr])
                rf_r2.append(r2_score(y, rf.predict(imp.transform(df[f].iloc[te]))))
        unit = "pp" if t == "coverage_pct" else "min"
        print(f"{t:13s} xgboost R2 = {ms(r2)}  MAE = {np.mean(mae):.2f} {unit} | "
              f"random forest R2 = {ms(rf_r2)}")


def max_gap(df, folds):
    print("\n--- max gap: plain regression vs two-stage ---")
    f = FEATS["max_gap_min"]
    win = float(df["max_gap_min"].max())       # analysis window in minutes
    print(f"window = {win:.0f} min | cells with no access in window: "
          f"{np.isclose(df['max_gap_min'], win).mean()*100:.2f}%")
    res = {"plain": [], "two-stage": []}
    f1s = []
    for tr, te in folds:
        Xtr, Xte = df[f].iloc[tr].to_numpy(), df[f].iloc[te].to_numpy()
        ytr, yte = df["max_gap_min"].iloc[tr].to_numpy(), df["max_gap_min"].iloc[te].to_numpy()
        has_acc = ~np.isclose(yte, win)

        p = XGBRegressor(**XGB).fit(Xtr, ytr).predict(Xte)
        res["plain"].append((r2_score(yte, p), mean_absolute_error(yte, p),
                             mean_absolute_error(yte[has_acc], p[has_acc])))

        # the classifier decides by itself at test time, no true labels used
        p, no_acc = TwoStageGap(win).fit(Xtr, ytr).predict(Xte)
        res["two-stage"].append((r2_score(yte, p), mean_absolute_error(yte, p),
                                 mean_absolute_error(yte[has_acc], p[has_acc])))
        f1s.append(f1_score(~has_acc, no_acc))

    for name, r in res.items():
        r = np.array(r)
        print(f"{name:10s} R2 = {ms(r[:, 0])} | MAE all cells = {r[:, 1].mean():.0f} min | "
              f"MAE cells with access = {r[:, 2].mean():.0f} min")
    print(f"no-access classifier F1 = {ms(f1s)}")


def leave_family_out(df):
    print("\n--- leave one family out ---")
    print(f"{'held out':10s}" + "".join(f"{t:>16s}" for t in TARGETS))
    for held in sorted(df["family"].unique()):
        tr, te = df[df["family"] != held], df[df["family"] == held]
        row = f"{held:10s}"
        for t in TARGETS:
            f = FEATS[t]
            p = XGBRegressor(**XGB).fit(tr[f], tr[t]).predict(te[f])
            row += f"   R2={r2_score(te[t], p):8.3f}"
        print(row)
    print("note: the held-out family's own columns are empty in training, so this is\n"
          "      partly physical and partly feature extrapolation")


def runtime(df):
    print("\n--- runtime ---")
    win = float(df["max_gap_min"].max())
    ids = df["design_id"].unique()[::5]          # 100 designs across all families
    sub = df[df["design_id"].isin(ids)]
    # inference cost depends on model size, not on how much data it was trained on
    cov = XGBRegressor(**XGB).fit(sub[FEATS["coverage_pct"]], sub["coverage_pct"])
    mg = XGBRegressor(**XGB).fit(sub[FEATS["mean_gap_min"]], sub["mean_gap_min"])
    xg = TwoStageGap(win).fit(sub[FEATS["max_gap_min"]], sub["max_gap_min"])

    def predict_all(block):
        cov.predict(block[FEATS["coverage_pct"]])
        mg.predict(block[FEATS["mean_gap_min"]])
        xg.predict(block[FEATS["max_gap_min"]])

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
    print(f"surrogate, 1 design, all 3 metrics:  {one*1000:.1f} ms")
    print(f"surrogate, batch of {len(ids)} designs:     {batch:.2f} s "
          f"({per_design*1000:.1f} ms per design)")

    try:
        import generate_cells as g
        from skyfield.api import load as skload
        ts = skload.timescale()
        jds, frs, jd_ut1, ep, _ = g._time_arrays(ts)
        obs, up, ng, _, _ = g.build_grid()
        sims = []
        for fam in ["walker", "rgt", "molniya", "lfc"]:
            des = g.SAMPLERS[fam](1, g.RNG_SEED)[0]
            t0 = time.perf_counter()
            g.compute_cell_labels(des, jds, frs, jd_ut1, ep, obs, up, ng)
            sims.append(time.perf_counter() - t0)
        med = float(np.median(sims))
        print(f"simulator, 1 design (median of 4 families): {med:.1f} s")
        print(f"speed-up: ~{med/one:,.0f}x single, ~{med/per_design:,.0f}x batched")
    except Exception as e:
        print(f"simulator timing skipped ({e}), run next to generate_cells.py")


def main():
    # pick one part with an argument: acc, maxgap, lfo, bench (default: all)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    df = load_data()
    print(f"{len(df):,} rows | {df['design_id'].nunique()} designs")
    folds = get_folds(df)
    if which in ("all", "acc"):
        accuracy(df, folds)
    if which in ("all", "maxgap"):
        max_gap(df, folds)
    if which in ("all", "lfo"):
        leave_family_out(df)
    if which in ("all", "bench"):
        runtime(df)


if __name__ == "__main__":
    main()
