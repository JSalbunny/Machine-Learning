from data.data import x_data, y_data, x_test
import numpy as np
from sklearn.decomposition import PCA
from spectral_clustering import spectral_clustering, evaluate_clusters_print

"""
When printing the singular values for each feature, we can see that they all are roughly the same.
Hence, they each have roughly the same energy density, so they roughly contain the same amount of important information.
For that reason, a good hypotheses is that PCA will not improve results.

Executing PCA and analysing the results confirms that hypotheses.
"""

# Perform SVD on the dataset
U, S, VT = np.linalg.svd(x_data)

# S is an array of singular values
singular_values = S

# Print the singular values for each feature
for i, singular_value in enumerate(singular_values):
    print(f"Singular Value for Feature {i + 1}: {singular_value}")

def pca(amt_components):
    pca = PCA(n_components=amt_components)
    pca.fit(x_data)
    x_data_reduced = pca.transform(x_data)

    cluster0_x, cluster0_y, cluster1_x, cluster1_y = spectral_clustering('nearest_neighbors', x_data_reduced, y_data)
    evaluate_clusters_print(cluster0_x, cluster0_y, cluster1_x, cluster1_y, f'pca with n = {amt_components} & nearest neighbours')

pca(1)
pca(2)
pca(3)