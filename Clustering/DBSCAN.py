# import data
from data.data import x_data, y_data, x_test

# import clustering technique
from sklearn.cluster import DBSCAN

""""
DBSCAN doesn't work because it defines an amount of clusters based on the density of points, we can't predefine
the amount of clusters. It doesn't detect points in a line but it detects points that are close to eachother.
"""

db = DBSCAN(eps=0.6, min_samples=3).fit(x_data)
labels = db.labels_

# Number of clusters in labels, ignoring noise if present.
n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
n_noise_ = list(labels).count(-1)

print("Estimated number of clusters: %d" % n_clusters_)
print("Estimated number of noise points: %d" % n_noise_)