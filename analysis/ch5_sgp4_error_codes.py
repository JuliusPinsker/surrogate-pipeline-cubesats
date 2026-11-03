import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
# sgp4 error codes and propagation branch (near earth 'n' / deep space 'd') of all 500 designs
import numpy as np
from sgp4.api import SatrecArray
from skyfield.api import load
import generate_cells as g
ts = load.timescale()
jds, frs, ju, ep, n = g._time_arrays(ts)
bad = 0; tot = 0; methods = {}
for fam, s in g.SAMPLERS.items():
    for des in s(g.BATCH[fam], g.RNG_SEED):
        recs = [g.make_satrec(*el[:6], ep, *el[6:]) for el in des["sats"]]
        e, r, v = SatrecArray(recs).sgp4(jds, frs)
        tot += 1; bad += int(np.any(e != 0))
        for rec in recs:
            methods.setdefault(fam, set()).add(rec.method)
print("designs", tot, "with any sgp4 error code", bad, {k: sorted(v) for k, v in methods.items()})
