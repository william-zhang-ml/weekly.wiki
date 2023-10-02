```
import geopandas as gpd
from geopy import distance
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from sklearn.cluster import AgglomerativeClustering

FIGSIZE = (12, 12)

# get lat, lon
lon = np.array([-50, -50, 70, 70])
lat = np.array([21, 22, 0, 1])
latlon = np.stack([lat, lon], axis=1)

# compute clusters
num_loc = len(lon)
dist = np.empty((num_loc, num_loc))
for row in range(num_loc):
    for col in range(num_loc):
        dist[row, col] = distance.geodesic(latlon[row], latlon[col]).km
clusterer = AgglomerativeClustering(
    n_clusters=None,
    metric='precomputed',
    compute_full_tree=True,
    linkage='single',
    distance_threshold=200,
    compute_distances=True
)
clusterer.fit(dist)

# plot
fig, axes = plt.subplots(figsize=FIGSIZE)
worldmap = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
worldmap.plot(color="lightgrey", ax=axes)  # map
axes.plot(lon, lat, '.')

for curr_label in np.unique(clusterer.labels_):
    curr_lat = lat[clusterer.labels_ == curr_label]
    curr_lon = lon[clusterer.labels_ == curr_label]
    latmin, latmax = curr_lat.min(), curr_lat.max()
    lonmin, lonmax = curr_lon.min(), curr_lon.max()
    latrange = max(latmax - latmin, 5)
    lonrange = max(lonmax - lonmin, 5)
    axes.add_patch(
        Rectangle(
            (lonmin - 1, latmin - 1),
            1.1 * lonrange,
            1.1 * latrange,
            fill=False
        )
    )

# final formatting
axes.grid()
axes.set_xlim([-100, 100])
axes.set_ylim([-20, 40])
fig.tight_layout()
```