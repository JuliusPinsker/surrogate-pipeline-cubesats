import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
# table of the nested choice (Section 4.7): setting chosen in every outer fold and for the final model,
# with the inner mean absolute error of every setting of the grid
from common import load_tuning, TARGETS
tun = load_tuning()
grid = tun["grid"]
for t in TARGETS:
    print(f"\n{t}")
    print("  " + " ".join(f"{g['representation'][:3]}-{g['max_depth']:>2d}" for g in grid) + "   chosen")
    for k in [str(i) for i in range(5)] + ["final"]:
        c = tun[t]["folds"][k] if k != "final" else tun[t]["final"]
        print(f"  {k:>5s} " + " ".join(f"{s:8.2f}" for s in tun[t]["inner_mae"][k]) + f"   {c['representation']}, depth {c['max_depth']}")
