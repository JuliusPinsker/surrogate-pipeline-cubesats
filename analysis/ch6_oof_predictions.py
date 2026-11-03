import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# out-of-fold predictions on the five outer folds with the settings chosen inside each fold,
# accuracy by sampling group and by regime; the fitted models are kept for the importance scripts
import pickle, warnings, numpy as np
from sklearn.metrics import r2_score, mean_absolute_error
from common import load_data, get_folds, load_tuning, config, make_model, TARGETS, WINDOW_MIN
warnings.filterwarnings("ignore")

df = load_data(); tun = load_tuning(); fam = df.family.values
P = {t: np.zeros(len(df)) for t in TARGETS}
flag = {t: np.zeros(len(df), bool) for t in ("mean_gap_min", "max_gap_min")}
base = np.zeros(len(df))
y = {t: df[t].to_numpy() for t in TARGETS}
for k, (tr, te) in enumerate(get_folds(df)):
    models = {}
    for t in TARGETS:
        feats, depth = config(t, k, tun)
        m = make_model(t, depth).fit(df[feats].iloc[tr], df[t].iloc[tr])
        if t in flag:
            P[t][te], flag[t][te] = m.predict(df[feats].iloc[te], return_flag=True)
        else:
            P[t][te] = m.predict(df[feats].iloc[te])
        models[t] = (m, feats)
    pickle.dump(models, open(OUTDIR / f"models_fold{k}.pkl", "wb"))
    # reference for the intermittent maximum gap: training-fold mean of the same group
    trm = np.zeros(len(df), bool); trm[tr] = True
    yx = y["max_gap_min"]
    for g in np.unique(fam):
        sel = trm & (fam == g) & (yx > 0) & (yx < WINDOW_MIN)
        base[te[fam[te] == g]] = yx[sel].mean()
    print("fold", k, "done", flush=True)
np.save(OUTDIR / "oof.npy", np.vstack([P["coverage_pct"], P["mean_gap_min"], P["max_gap_min"],
                                       flag["max_gap_min"], base, flag["mean_gap_min"]]))

print("pooled out-of-fold, all rows")
for t in TARGETS:
    print(f"  {t:13s} R2 {r2_score(y[t], P[t]):.3f}  MAE {mean_absolute_error(y[t], P[t]):.2f}")
print("\nper sampling group (pooled out-of-fold)")
for g in ["walker", "rgt", "molniya", "lfc"]:
    m = fam == g
    if not m.any():
        continue
    print(f"  {g:8s} " + " | ".join(f"{t} R2 {r2_score(y[t][m], P[t][m]):.3f} MAE {mean_absolute_error(y[t][m], P[t][m]):.2f}"
                                  for t in TARGETS)
          + f" | coverage label mean {y['coverage_pct'][m].mean():.1f} std {y['coverage_pct'][m].std():.1f}")

yx, px = y["max_gap_min"], P["max_gap_min"]
noacc = np.isclose(yx, WINDOW_MIN); inter = (~noacc) & (yx > 0); fp = flag["max_gap_min"] & ~noacc
print("\nclassifier (maximum gap): wrongly assigned", fp.sum(), "missed", (noacc & ~flag["max_gap_min"]).sum())
print("\nintermittent maximum gap: n, label mean/std | R2, MAE | without wrongly assigned rows: n, R2, MAE, median AE | wrongly assigned | reference MAE, R2")
for g in ["all", "walker", "rgt", "molniya", "lfc"]:
    m = inter & ((fam == g) if g != "all" else True); m2 = m & ~fp
    print(f"  {g:8s} n {m.sum():7d} mean {yx[m].mean():6.0f} std {yx[m].std():6.0f} | R2 {r2_score(yx[m], px[m]):8.3f} "
          f"MAE {mean_absolute_error(yx[m], px[m]):5.0f} | n {m2.sum():7d} R2 {r2_score(yx[m2], px[m2]):6.3f} "
          f"MAE {mean_absolute_error(yx[m2], px[m2]):5.0f} medAE {np.median(np.abs(yx[m2] - px[m2])):5.0f} | {(m & fp).sum():5d} | "
          f"ref MAE {mean_absolute_error(yx[m], base[m]):5.0f} R2 {r2_score(yx[m], base[m]):.3f}")
