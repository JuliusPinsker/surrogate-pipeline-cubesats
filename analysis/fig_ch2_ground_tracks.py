# Chapter 2 figure: 24 h ground tracks of a Molniya-type orbit and a repeat-ground-track orbit, Europe marked
# the two orbits are representative examples of the families, not designs taken from the dataset
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from skyfield.api import load, wgs84, EarthSatellite
from sgp4.api import Satrec, WGS72
from sgp4.exporter import export_tle

ts = load.timescale()
MU = 398600.4418        # Earth gravitational parameter (km^3/s^2)


def make_satellite(a_km, ecc, inc_deg, raan_deg, argp_deg, ma_deg, epoch):
    # builds an SGP4 satellite from classical elements and wraps it for Skyfield
    n_rad_min = np.sqrt(MU / a_km ** 3) * 60.0
    rec = Satrec()
    rec.sgp4init(WGS72, "i", 5, epoch, 0.0, 0.0, 0.0, ecc, np.radians(argp_deg), np.radians(inc_deg),
                 np.radians(ma_deg), n_rad_min, np.radians(raan_deg))
    line1, line2 = export_tle(rec)
    return EarthSatellite(line1, line2, "sat", ts)


def ground_track(sat, hours, step_min=2.0):
    # longitude and latitude of the sub-satellite point every 2 min
    minutes = np.arange(0, hours * 60, step_min)
    geo = wgs84.geographic_position_of(sat.at(ts.utc(2026, 1, 1, 0, minutes)))
    return geo.longitude.degrees, geo.latitude.degrees


def plot_track(ax, lon, lat, **kw):
    # splits the line where it jumps across +-180 deg so no horizontal streaks appear
    lon = np.asarray(lon)
    start = 0
    for j in list(np.where(np.abs(np.diff(lon)) > 180)[0]) + [len(lon)]:
        ax.plot(lon[start:j + 1], lat[start:j + 1], transform=ccrs.PlateCarree(), **kw)
        kw.pop("label", None)
        start = j + 1


epoch = ts.utc(2026, 1, 1).tt - 2433281.5                     # SGP4 epoch: days since 31 Dec 1949

a_molniya = (MU * (12 * 3600 / (2 * np.pi)) ** 2) ** (1 / 3)  # 12 h period
molniya = make_satellite(a_molniya, 0.70, 63.4, 40.0, 270.0, 0.0, epoch)   # apogee in the north
a_rgt = (MU * (86400 / 14 / (2 * np.pi)) ** 2) ** (1 / 3)     # 14 revolutions per day
rgt = make_satellite(a_rgt, 0.001, 65.0, 20.0, 0.0, 0.0, epoch)

lon_m, lat_m = ground_track(molniya, hours=24)
lon_r, lat_r = ground_track(rgt, hours=24)

fig = plt.figure(figsize=(9, 5.5))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#efefe8")
ax.add_feature(cfeature.OCEAN, facecolor="#dbe9f2")
ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
gl.top_labels = False
gl.right_labels = False

plot_track(ax, lon_m, lat_m, color="#b03030", linewidth=1.2, label="Molniya-type HEO")
plot_track(ax, lon_r, lat_r, color="#20558a", linewidth=1.2, label="Repeat ground track")
ax.plot([-10, 40, 40, -10, -10], [35, 35, 72, 72, 35], transform=ccrs.PlateCarree(),
        color="black", linewidth=1.0, linestyle="--", label="European region")     # analysis region

ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig("ground_tracks.pdf", bbox_inches="tight")
print("saved ground_tracks.pdf")
