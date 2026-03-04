import numpy as np

# data import
x_data = np.load('data/X_train_regression2.npy')
y_data = np.load('data/y_train_regression2.npy')
x_test = np.load ('data/X_test_regression2.npy')

# clusters data import
cluster0_x = np.load('data/clusters/cluster0_x.npy')
cluster0_y = np.load('data/clusters/cluster0_y.npy')
cluster1_x = np.load('data/clusters/cluster1_x.npy')
cluster1_y = np.load('data/clusters/cluster1_y.npy')

# CROSS VALIDATORS
p_range = np.arange(2, 4)   # leave p out
k_range = np.arange(2, 9)  # k is amount of folds
n_range = np.arange(1, 9)  # n is amount of test samples

# REGRESSION METHODS

#  lasso
alpha_range_lasso_kf = np.arange(0.5, 1.5, 0.01)
alpha_range_lasso_loo = np.arange(0.001, 0.011, 0.001)
alpha_range_lasso_ss = alpha_range_lasso_loo

# ridge
alpha_range_ridge_kf = np.arange(0.1, 1.01, 0.01)
alpha_range_ridge_loo = np.arange(0.1, 1.01, 0.01)
alpha_range_ridge_ss = np.arange(0.1, 2.01, 0.01)