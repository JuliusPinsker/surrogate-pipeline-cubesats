# learning curve: does accuracy on unseen designs still improve with more training designs?
import sys
import warnings
import numpy as np
from sklearn.metrics import r2_score
from common import load_data, load_tuning, config, make_model, TARGETS, SEED

warnings.filterwarnings("ignore")

SIZES = [50, 100, 200, 300, 400]
N_REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3   # different random test sets

df = load_data()
tun = load_tuning()
fam_of = df.groupby("design_id")["family"].first()
scores = {t: {n: [] for n in SIZES} for t in TARGETS}

for rep in range(N_REPEATS):
    rng = np.random.default_rng(SEED + rep)
    test_ids, pool = [], {}
    # hold out 20% of each group as the test set, the rest is the training pool
    for f, ids in fam_of.groupby(fam_of).groups.items():
        ids = rng.permutation(np.array(list(ids), dtype=object))
        k = round(len(ids) * 0.2)
        test_ids += list(ids[:k])
        pool[f] = list(ids[k:])
    n_pool = sum(len(v) for v in pool.values())
    test = df[df["design_id"].isin(test_ids)]

    for n in SIZES:
        # same group mix as the full dataset, nested so bigger sets contain smaller ones
        train_ids = [i for v in pool.values() for i in v[:round(n * len(v) / n_pool)]]
        train = df[df["design_id"].isin(train_ids)]
        for t in TARGETS:
            feats, depth = config(t, None, tun)   # settings of the final model
            p = make_model(t, depth).fit(train[feats], train[t]).predict(test[feats])
            scores[t][n].append(r2_score(test[t], p))
    print(f"repeat {rep + 1}/{N_REPEATS} done", flush=True)

print(f"\nR2 on unseen designs, mean +/- std over {N_REPEATS} test set(s)")
print(f"{'designs':>8s}" + "".join(f"{t:>20s}" for t in TARGETS))
for n in SIZES:
    print(f"{n:8d}" + "".join(f"{np.mean(scores[t][n]):>13.3f} +/- {np.std(scores[t][n]):.3f}"
                             for t in TARGETS))

# machine-readable copy for the figure script
import pandas as pd
pd.DataFrame([dict(designs=n, target=t, r2_mean=np.mean(scores[t][n]), r2_std=np.std(scores[t][n]))
              for n in SIZES for t in TARGETS]).to_csv("results/learning_curve.csv", index=False)
