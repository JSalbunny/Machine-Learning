from data.data import x_data, y_data, x_test
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture   #import the GMM splitting algorithm 

"""
GMM is useful for data that is clustered together according to a Gaussian distribution, but that's
not the case for our data. Our data is clustered together in relation to two linear lines.
"""

def GMM(x, axis):
    gmm = GaussianMixture(n_components= 2, random_state=42)
    gmm.fit(x)
    probability = gmm.predict_proba(x)
    clusters_value = probability.argmax(axis=axis)
    X_model_1 = x[clusters_value == 0]
    X_model_2 = x[clusters_value == 1]
    return X_model_1, X_model_2, clusters_value
 

X_model_1, X_model_2, Y_model_1, Y_model_2, clusters_value = GMM(x_data, y_data)

# plotting GMM
plt.figure()
plt.title('GMM')
plt.xlabel('X_model_1, X_model_2')
plt.ylabel('Y_model_1', 'Y_model_2')
plt.grid(True)
plt.plot(X_model_1, Y_model_1, linestyle='', marker='.', color='red', label='Model 1')
plt.plot(X_model_2, Y_model_2, linestyle='', marker='.', color='blue', label='Model 2')