# splits the gap errors by regime and group so the overall R2 can't hide weak spots
import warnings
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, f1_score, recall_score
from common import load_data, get_folds, load_tuning, config, make_model, GAP_TARGETS, WINDOW_MIN

warnings.filterwarnings("ignore")

df = load_data()
tun = load_tuning()
fam = df["family"].to_numpy()

# out-of-fold predictions, the classifier makes its own call on every test point
pred = {t: np.zeros(len(df)) for t in GAP_TARGETS}
no_acc_pred = np.zeros(len(df), dtype=bool)
for k, (tr, te) in enumerate(get_folds(df)):
    for t in GAP_TARGETS:
        feats, depth = config(t, k, tun)
        p, na = make_model(t, depth).fit(df[feats].iloc[tr], df[t].iloc[tr]).predict(
            df[feats].iloc[te], return_flag=True)
        pred[t][te] = p
        if t == "max_gap_min":
            no_acc_pred[te] = na

no_acc = np.isclose(df["max_gap_min"].to_numpy(), WINDOW_MIN)
has_acc = ~no_acc
intermittent = has_acc & (df["max_gap_min"].to_numpy() > 0)


def show(label, mask, y, p):
    if mask.sum() == 0:
        return
    print(f"  {label:32s} n={mask.sum():>7d}  R2={r2_score(y[mask], p[mask]):8.3f}  "
          f"MAE={mean_absolute_error(y[mask], p[mask]):6.0f} min")


for t in GAP_TARGETS:
    y, p = df[t].to_numpy(), pred[t]
    print(f"\n{t} (two-stage, 5-fold out-of-fold)")
    show("all points", np.ones(len(df), bool), y, p)
    show("points with access", has_acc, y, p)
    show("intermittent (gap > 0)", intermittent, y, p)
    for f in ["walker", "rgt", "lfc", "molniya"]:
        show(f"  intermittent, {f}", intermittent & (fam == f), y, p)

print(f"\nno-access classifier (maximum gap): F1 = {f1_score(no_acc, no_acc_pred):.3f}  "
      f"recall = {recall_score(no_acc, no_acc_pred):.3f}")
print(f"points with access wrongly called no-access: {(has_acc & no_acc_pred).sum()}")
print(f"no-access points missed: {(no_acc & ~no_acc_pred).sum()}")
