import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root (contains common.py)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUTDIR = ROOT / "analysis" / "output"; OUTDIR.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from common import load_data
df=load_data(); O=np.load(str(OUTDIR/"oof.npy"))
df["pc"],df["pm"],df["px"],df["na"]=O[0],O[1],O[2],O[3].astype(bool)
df["ec"]=(df.pc-df.coverage_pct).abs(); df["ex"]=(df.px-df.max_gap_min).abs(); df["sc"]=df.pc-df.coverage_pct
# spatial: per-point MAE over designs
g=df.groupby(["cell_lat_deg","cell_lon_deg"]).agg(mae=("ec","mean"),bias=("sc","mean"),lab=("coverage_pct","mean"))
print("per-point coverage MAE: min %.2f median %.2f max %.2f"%(g.mae.min(),g.mae.median(),g.mae.max()))
print(g.sort_values("mae").head(3)); print(g.sort_values("mae").tail(3))
lat=df.groupby("cell_lat_deg").agg(mae=("ec","mean"),bias=("sc","mean"),lab=("coverage_pct","mean"),xmae=("ex","mean"))
print(lat.iloc[[0,5,10,15,20,25,30,35,37]].round(2))
lon=df.groupby("cell_lon_deg").ec.mean(); print("lon MAE range %.2f-%.2f"%(lon.min(),lon.max()))
# per latitude by group
print(df.groupby(["family",pd.cut(df.cell_lat_deg,[34,45,55,65,72])]).ec.mean().unstack().round(2))
# design level
d=df.groupby("design_id").agg(f=("family","first"),y=("coverage_pct","mean"),p=("pc","mean"),pmae=("ec","mean"),
   alt=("altitude_km","first"),sma=("sma_km","first"),inc=("inclination_deg","first"),T=("total_sats","first"),P=("n_planes","first"),xmae=("ex","mean"))
d["alt2"]=d.sma-6378.137
for f in ["walker","rgt","molniya","lfc"]:
    s=d[d.f==f]; print(f,"point-MAE per design: median %.2f, min %.2f max %.2f"%(s.pmae.median(),s.pmae.min(),s.pmae.max()))
c=d[d.f.isin(["walker","lfc"])]
print("\nWalker+LFC design point-MAE by bins")
for col,bins in [("alt2",[400,675,950,1225,1500]),("inc",[40,55,70,85,100]),("T",[0,15,30,45,60]),("P",[0,2,4,8,20])]:
    print(col, c.groupby(pd.cut(c[col],bins,include_lowest=True)).agg(n=("pmae","size"),mae=("pmae","mean"),cov=("y","mean"),xmae=("xmae","mean")).round(2).to_string())
print("\nall circular incl rgt by inclination")
cc=d[d.f!="molniya"]; print(cc.groupby(pd.cut(cc.inc,[40,55,70,85,100],include_lowest=True)).pmae.agg(["size","mean"]).round(2))
# label coverage mean vs error relation
print("corr design pmae vs label mean cov (walker+lfc): %.2f"%np.corrcoef(c.pmae,c.y)[0,1])
print(c.groupby(pd.cut(c.y,[0,25,50,75,90,100])).pmae.agg(["size","mean"]).round(2))
d.to_csv(str(OUTDIR/"design_level.csv"))
g.to_csv(str(OUTDIR/"point_level.csv"))
