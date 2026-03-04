from regression import lasso_regression, ridge_regression
from regression import lasso_simple, ridge_simple
from data.data import cluster0_x, cluster0_y, cluster1_x, cluster1_y

"""
This script applies lasso and ridge regression on the clusters, and the result is saved in csv files.
"""

lasso_regression(cluster0_x, cluster0_y, cluster1_x, cluster1_y)
avg_sse_simple_lasso = (lasso_simple(cluster0_x, cluster0_y) + lasso_simple(cluster1_x, cluster1_y)) / 2
print(f'result of simple lasso: {avg_sse_simple_lasso}')

ridge_regression(cluster0_x, cluster0_y, cluster1_x, cluster1_y)
avg_sse_simple_ridge = (ridge_simple(cluster0_x, cluster0_y) + ridge_simple(cluster1_x, cluster1_y)) / 2
print(f'result of simple ridge: {avg_sse_simple_ridge}')