# Chapter 2 figure: the European analysis region (35-72 N, 10 W-40 E) on a map of Europe
# needs cartopy; the first run downloads the Natural Earth coastlines once
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from plot_style import plt, save, INK, CM

LAT_MIN, LAT_MAX = 35.0, 72.0        # region used for the whole thesis
LON_MIN, LON_MAX = -10.0, 40.0

fig = plt.figure(figsize=(11.0 * CM, 10.0 * CM), layout="constrained")
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([LON_MIN - 5, LON_MAX + 5, LAT_MIN - 3, LAT_MAX + 3], crs=ccrs.PlateCarree())

# plain map background in greys: land, sea, coastlines and borders
ax.add_feature(cfeature.LAND, facecolor="#E3E7EA")
ax.add_feature(cfeature.OCEAN, facecolor="white")
ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#555555")
ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#95A2AB")

# the analysis region, drawn as in the ground-track figure (the grid points are described in Chapter 4)
ax.plot([LON_MIN, LON_MAX, LON_MAX, LON_MIN, LON_MIN], [LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX, LAT_MIN],
        transform=ccrs.PlateCarree(), color=INK, linewidth=1.4, linestyle="--", label="European region")

# labelled latitude and longitude lines on the left and bottom only
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#B0B9BF")
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = gl.ylabel_style = {"size": 9, "color": INK}

fig.legend(loc="outside lower center", fontsize=9, frameon=False)
save(fig, "europe_region")
