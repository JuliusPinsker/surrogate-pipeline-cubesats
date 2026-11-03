import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
df=pd.read_csv("training_data2.csv")
W=43200.0
print("rows",len(df),"cols",df.shape[1],"designs",df.design_id.nunique())
print("per-design rows", df.groupby("design_id").size().unique())
print("missing labels", df[["coverage_pct","mean_gap_min","max_gap_min"]].isna().sum().sum())
print("dup design+cell", df.duplicated(["design_id","cell_lat_deg","cell_lon_deg"]).sum())
c,m,x=df.coverage_pct.values,df.mean_gap_min.values,df.max_gap_min.values
print("cov range",c.min(),c.max(),"mean range",m.min(),m.max(),"max range",x.min(),x.max())
print("max gap multiple of 2:", np.allclose(np.mod(x,2),0))
print("mean<=max:", np.all(m<=x+1e-9))
print("cov==0 <=> max==W:", np.array_equal(np.isclose(c,0),np.isclose(x,W)), np.isclose(c,0).sum())
print("cov==100 <=> max==0:", np.array_equal(np.isclose(c,100),np.isclose(x,0)), np.isclose(c,100).sum())
# number of gaps implied: total gap time / mean gap must be integer
tot=(1-c/100)*W
mask=m>0
n=tot[mask]/m[mask]
print("implied gap count integer (|dev|<1e-3):", np.mean(np.abs(n-np.round(n))<1e-3), "max dev", np.abs(n-np.round(n)).max())
print("max<=total gap:", np.all(x[mask]<=tot[mask]+1e-6))
# coverage multiple of 1/216 (one step of 21600 in percent)
k=c*21600/100
print("coverage on step grid:", np.abs(k-np.round(k)).max())
