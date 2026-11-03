# chooses the feature representation and the tree depth of every target inside the training
# folds only (nested cross-validation), so the reported test folds never take part in a choice
import json
import os
import sys
import time
import warnings
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import mean_absolute_error
from common import (load_data, get_folds, make_model, TARGETS, GRID, REPRESENTATIONS,
                    SEED, TUNING_JSON)

warnings.filterwarnings("ignore")
N_INNER = 3


def thin(df):
    # tuning runs on every second latitude and longitude of each design (494 of 1938 points),
    # all 500 designs stay in, only the number of neighbouring points per design is reduced
    keep = (((df["cell_lat_deg"] - 35) % 2 == 0) & ((df["cell_lon_deg"] + 10) % 2 == 0))
    return df[keep.to_numpy()]


def inner_choice(df_train, target):
    # mean absolute error of every grid setting over inner folds made of training designs only
    d = thin(df_train).reset_index(drop=True)
    inner = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + 1)
    splits = list(inner.split(d, d["family"], groups=d["design_id"]))
    scores = []
    for c in GRID:
        feats = REPRESENTATIONS[c["representation"]]
        err = np.zeros(len(d))
        for tr, te in splits:
            m = make_model(target, c["max_depth"]).fit(d[feats].iloc[tr], d[target].iloc[tr])
            err[te] = np.abs(m.predict(d[feats].iloc[te]) - d[target].iloc[te].to_numpy())
        scores.append(float(err.mean()))
    best = int(np.argmin(scores))
    return GRID[best], scores


def main():
    df = load_data()
    folds = get_folds(df)
    targets = sys.argv[1].split(",") if len(sys.argv) > 1 else TARGETS
    out = json.load(open(TUNING_JSON)) if os.path.exists(TUNING_JSON) else {}
    out["grid"] = GRID
    for t in targets:
        t0 = time.time()
        res = {"folds": {}, "inner_mae": {}}
        for k, (tr, _) in enumerate(folds):
            best, scores = inner_choice(df.iloc[tr], t)
            res["folds"][str(k)] = best
            res["inner_mae"][str(k)] = scores
            print(f"{t} fold {k}: {best} | inner MAE per setting "
                  + " ".join(f"{s:.2f}" for s in scores), flush=True)
        # the final model (benchmark, runtime, global grid) uses the choice made on all designs
        best, scores = inner_choice(df, t)
        res["final"] = best
        res["inner_mae"]["final"] = scores
        print(f"{t} final: {best} | {time.time() - t0:.0f} s", flush=True)
        out[t] = res
        os.makedirs(os.path.dirname(TUNING_JSON), exist_ok=True)
        json.dump(out, open(TUNING_JSON, "w"), indent=1)


if __name__ == "__main__":
    main()
