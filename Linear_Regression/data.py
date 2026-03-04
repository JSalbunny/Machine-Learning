import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# INPUT DATA
x_data = np.load('X_train_regression1.npy')
y_data = np.load('y_train_regression1.npy')
x_test_data = np.load('X_test_regression1.npy')

# CROSS VALIDATORS
p_range = np.arange(2, 4)   # leave p out
k_range = np.arange(2, 16)  # k is amount of folds
n_range = np.arange(1, 15)  # n is amount of test samples

# REGRESSION METHODS

# ridge
alpha_range_ridge = np.arange(0.1, 10.1, 0.1)

#lasso
alpha_range_lasso = np.arange(0.001, 0.201, 0.001)

# elastic net
alpha_range_elasticnet = np.arange(0.05, 1.05, 0.05)
l1_range_elasticnet = np.arange(0.005,0.705, 0.005)

# proximity parameter for removing duplicates
proximity = 0.1