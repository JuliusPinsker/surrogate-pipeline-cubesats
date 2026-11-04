# Chapter 2 figure: ground tracks over 24 h of the first satellite of two designs of the dataset, a repeat-ground-track
# design with the ratio 14/1 and a Molniya design, both built by generate_cells.py (J2 repeat condition, conversion
# of the mean motion and iteration) and propagated with the labelling pipeline; the European region is marked.
# needs cartopy; the first run downloads the Natural Earth coastlines once
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from sgp4.api import jday
from skyfield.api import load
from plot_style import plt, save, COLOR, INK, FULL, CM
import generate_cells as g

ts = load.timescale()
_, _, _, ep, _ = g._time_arrays(ts)
y, mo, d, h, mi, se = g.EPOCH
jd0, fr0 = jday(y, mo, d, h, mi, se)
secs = np.arange(0.0, 86400.0 + 60.0, 60.0)                        # 24 h at 60 s
jds, frs = np.full(secs.size, jd0), fr0 + secs / 86400.0
ju = ts.utc(y, mo, d, h, mi, se + secs).ut1


def track(design):
    # geodetic latitude and longitude of the sub-satellite point of the first satellite
    x, yy, z = g.propagate_ecef(dict(sats=[design["sats"][0]]), jds, frs, ju, ep)[0]
    lat = np.degrees(np.arctan(np.tan(np.arctan2(z, np.hypot(x, yy))) / (1 - g.E2)))
    return np.degrees(np.arctan2(yy, x)), lat


def plot_track(ax, lon, lat, **kw):
    # splits the line where it jumps across +-180 deg so no horizontal streaks appear
    start = 0
    for j in list(np.where(np.abs(np.diff(lon)) > 180)[0]) + [len(lon) - 1]:
        ax.plot(lon[start:j + 1], lat[start:j + 1], transform=ccrs.PlateCarree(), **kw)
        kw.pop("label", None)
        start = j + 1


rgt = next(des for des in g.sample_rgt(g.BATCH["rgt"], g.RNG_SEED)
           if des["repeat_revs"] == 14 and des["repeat_days"] == 1)
mol = g.sample_molniya(g.BATCH["molniya"], g.RNG_SEED)[0]
lon_r, lat_r = track(rgt)
lon_m, lat_m = track(mol)
print(f"rgt: inclination {rgt['inclination_deg']:.1f} deg, target {rgt['target_lat_deg']:.1f} N {rgt['target_lon_deg']:.1f} E")
print(f"molniya: apogee longitude {mol['target_lon_deg']:.1f} E")

fig = plt.figure(figsize=(FULL, 9.5 * CM), layout="constrained")
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#E3E7EA")
ax.add_feature(cfeature.OCEAN, facecolor="white")
ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#555555")
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#B0B9BF")
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = gl.ylabel_style = {"size": 9, "color": INK}
plot_track(ax, lon_r, lat_r, color=COLOR["rgt"], linewidth=1.3, label="Repeat ground track, ratio 14/1")
plot_track(ax, lon_m, lat_m, color=COLOR["molniya"], linewidth=1.3, label="Molniya")
ax.plot([-10, 40, 40, -10, -10], [35, 35, 72, 72, 35], transform=ccrs.PlateCarree(),
        color=INK, linewidth=1.0, linestyle="--", label="European region")
fig.legend(loc="outside lower center", ncol=3, fontsize=9, frameon=False)
save(fig, "ground_tracks")
