# Chapter 2 figure: the European analysis region (35-72 N, 10 W-40 E) on a map of Europe
# needs cartopy; the first run downloads the Natural Earth coastlines once
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

LAT_MIN, LAT_MAX = 35.0, 72.0        # region used for the whole thesis
LON_MIN, LON_MAX = -10.0, 40.0

fig = plt.figure(figsize=(7, 6))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([LON_MIN - 5, LON_MAX + 5, LAT_MIN - 3, LAT_MAX + 3], crs=ccrs.PlateCarree())

# plain map background: land, sea, coastlines and borders
ax.add_feature(cfeature.LAND, facecolor="#efefe8")
ax.add_feature(cfeature.OCEAN, facecolor="#dbe9f2")
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="grey")

# the analysis region as a red box (grid points left out on purpose, the grid is described in Chapter 4)
ax.plot([LON_MIN, LON_MAX, LON_MAX, LON_MIN, LON_MIN], [LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX, LAT_MIN],
        transform=ccrs.PlateCarree(), color="#b03030", linewidth=1.8, label="Analysis region")

# labelled latitude and longitude lines on the left and bottom only
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5, linestyle="--")
gl.top_labels = False          # older cartopy: gl.xlabels_top = False
gl.right_labels = False        # older cartopy: gl.ylabels_right = False

ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig("europe_region.pdf", bbox_inches="tight")
print("saved europe_region.pdf")
