import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
import numpy as np
from skyfield.api import load
import generate_cells as g
ts=load.timescale()
g.GRID_RES_DEG=5.0; g.WINDOW_DAYS=10
obs,up,ng,_,_=g.build_grid()
for fam in ["walker","rgt","molniya","lfc"]:
    des=g.SAMPLERS[fam](1,g.RNG_SEED)[0]
    out={}
    for step in [120,30]:
        g.TIMESTEP_S=step
        jds,frs,ju,ep,_=g._time_arrays(ts)
        vis=g._compute_visible(des,jds,frs,ju,ep,obs,up,ng)
        ngaps=[];acc=[]
        for v in vis:
            d=np.diff(np.concatenate(([0],v.astype(int),[0])))
            st=np.flatnonzero(d==1); en=np.flatnonzero(d==-1)
            acc+=list((en-st)*step/60)
            if not v.all():
                idx=np.flatnonzero(np.diff(np.concatenate(([1],v.astype(int),[1]))))
                ngaps.append(len(idx)//2)
        acc=np.array(acc)
        out[step]=(sum(ngaps),len(acc),np.median(acc) if len(acc) else 0,(acc<=2).sum())
        print(fam,des['total_sats'],step,"gaps",sum(ngaps),"accesses",len(acc),"median access min",np.median(acc) if len(acc) else None,"accesses<=2min",(acc<=2).sum())
