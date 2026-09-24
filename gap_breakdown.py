# splits the gap errors by regime and family so the overall R2 can't hide weak spots
import warnings
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, f1_score, recall_score
from common import load_data, FEATS, TwoStageGap, SEED

warnings.filterwarnings("ignore")

df = load_data()
win = float(df["max_gap_min"].max())
X = df[FEATS["max_gap_min"]].to_numpy()
fam = df["family"].to_numpy()

# out-of-fold predictions, the classifier makes its own call on every test cell
pred = {"max_gap_min": np.zeros(len(df)), "mean_gap_min": np.zeros(len(df))}
no_acc_pred = np.zeros(len(df), dtype=bool)
folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, fam, groups=df["design_id"])
for tr, te in folds:
    for t in pred:
        p, na = TwoStageGap(win).fit(X[tr], df[t].to_numpy()[tr]).predict(X[te])
        pred[t][te] = p
        if t == "max_gap_min":
            no_acc_pred[te] = na

no_acc = np.isclose(df["max_gap_min"].to_numpy(), win)
has_acc = ~no_acc
intermittent = has_acc & (df["max_gap_min"].to_numpy() > 0)


def show(label, mask, y, p):
    print(f"  {label:32s} n={mask.sum():>7d}  R2={r2_score(y[mask], p[mask]):8.3f}  "
          f"MAE={mean_absolute_error(y[mask], p[mask]):6.0f} min")


for t in pred:
    y, p = df[t].to_numpy(), pred[t]
    print(f"\n{t} (two-stage, 5-fold out-of-fold)")
    show("all cells", np.ones(len(df), bool), y, p)
    show("cells with access", has_acc, y, p)
    show("intermittent (gap > 0)", intermittent, y, p)
    for f in ["walker", "rgt", "lfc", "molniya"]:
        show(f"  intermittent, {f}", intermittent & (fam == f), y, p)

print(f"\nno-access classifier: F1 = {f1_score(no_acc, no_acc_pred):.3f}  "
      f"recall = {recall_score(no_acc, no_acc_pred):.3f}")
print(f"cells with access wrongly called no-access: {(has_acc & no_acc_pred).sum()}")
print(f"no-access cells missed: {(no_acc & ~no_acc_pred).sum()}")
