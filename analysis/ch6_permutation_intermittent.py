import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# increase of the maximum-gap MAE on the intermittent points of the test folds when one group of
# inputs is permuted (same permutation scheme as the grouped importance)
# needs the fold models from ch6_oof_predictions.py
import pickle, warnings, numpy as np
from sklearn.metrics import mean_absolute_error
from common import load_data, get_folds, WINDOW_MIN
from analysis.ch6_permutation_importance_grouped import SETS, permute
warnings.filterwarnings("ignore")

df = load_data(); t = "max_gap_min"
inc = {name: [] for name in SETS}; base = []
for k, (tr, te) in enumerate(get_folds(df)):
    m, feats = pickle.load(open(OUTDIR / f"models_fold{k}.pkl", "rb"))[t]
    rng = np.random.default_rng(200 + k)
    T = df.iloc[te]; y = T[t].to_numpy(); mask = (y > 0) & (y < WINDOW_MIN)
    p0 = m.predict(T[feats]); b = mean_absolute_error(y[mask], p0[mask]); base.append(b)
    for name, cols in SETS.items():
        p = m.predict(permute(T, cols, rng)[feats])
        inc[name].append(mean_absolute_error(y[mask], p[mask]) - b)
print("baseline intermittent MAE %.1f min" % np.mean(base))
for name in sorted(inc, key=lambda n: -np.mean(inc[n])):
    print(f"  {name:32s} +{np.mean(inc[name]):8.1f} +/- {np.std(inc[name]):.1f} min")
