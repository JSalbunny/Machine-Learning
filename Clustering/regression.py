from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import Lasso, Ridge, LinearRegression
import numpy as np
from data.data import alpha_range_lasso_kf, alpha_range_lasso_loo, alpha_range_lasso_ss
from data.data import alpha_range_ridge_kf, alpha_range_ridge_loo, alpha_range_ridge_ss
from data.data import n_range, k_range, p_range
from data.data import cluster0_x, cluster0_y, cluster1_x, cluster1_y
from helpers.cross_validation import loo, lpo, kf, ss
from helpers.csv_helper import csv_value, csv_column, csv_table

"""
This script contains the regression methods used by other scripts.
For each cluster, ridge and lasso is executed using several values for the parameters, and the results
for each cluster separately as well as the average result is saved in csv files.
"""

def execute_regression(regression, splitted_data, x_data, y_data):

    sse_scores = []

    for train_idx, val_idx in splitted_data:

        # Split the data into train and validation sets for this fold
        x_train, x_test = x_data[train_idx], x_data[val_idx]
        y_train, y_test = y_data[train_idx], y_data[val_idx]
        
        # Fit the model to the training data
        regression.fit(x_train, y_train)
        
        # Make predictions on the validation data
        y_prediction = regression.predict(x_test)

        # Calculate sum of squared errors
        sse = np.sum((y_test - y_prediction) ** 2)

        sse_scores.append(sse)

    # take average of sse of all iterations
    total_sse = np.average(sse_scores)

    return total_sse

def lasso_regression(cluster0_x, cluster0_y, cluster1_x, cluster1_y):

    # loo
    cluster0_sse_loo = []
    cluster1_sse_loo = []

    for a in alpha_range_lasso_loo:
        lasso_regression_model = Lasso(alpha=a)
        cluster0_sse_loo.append(execute_regression(lasso_regression_model, loo(cluster0_x), cluster0_x, cluster0_y))
        cluster1_sse_loo.append(execute_regression(lasso_regression_model, loo(cluster1_x), cluster1_x, cluster1_y))
    
    avg_sse_loo = []
    for i in range(len(cluster0_sse_loo)):
        avg_sse_loo.append((cluster0_sse_loo[i] + cluster1_sse_loo[i])/2)

    rounded_alpha_range = [round(a, 4) for a in alpha_range_lasso_loo]  # round so that csv printing looks cleaner
    csv_column('alpha', 'sse', rounded_alpha_range, cluster0_sse_loo, 'results/cluster0/lasso/lasso_loo.csv')
    csv_column('alpha', 'sse', rounded_alpha_range, cluster1_sse_loo, 'results/cluster1/lasso/lasso_loo.csv')
    csv_column('alpha', 'sse', rounded_alpha_range, avg_sse_loo, 'results/average/lasso/lasso_loo.csv')

    print("loo finished")

    # # lpo
    # cluster0_sse_lpo_collection = []
    # cluster1_sse_lpo_collection = []

    # for a in alpha_range_lasso:
    #     cluster0_sse_lpo_alpha = []
    #     cluster1_sse_lpo_alpha = []
    #     lasso_regression_model = Lasso(alpha=a)

    #     for p in p_range:
    #         cluster0_sse_lpo_alpha.append(execute_regression(lasso_regression_model, lpo(cluster0_x, p), cluster0_x, cluster0_y))
    #         cluster1_sse_lpo_alpha.append(execute_regression(lasso_regression_model, lpo(cluster1_x, p), cluster1_x, cluster1_y))
        
    #     cluster0_sse_lpo_collection.append(cluster0_sse_lpo_alpha)
    #     cluster1_sse_lpo_collection.append(cluster1_sse_lpo_alpha)
    
    # avg_sse_lpo_collection = []
    # for i in range(len(cluster0_sse_lpo_collection)):
    #     avg_sse_lpo_collection.append([])
    #     for j in range(len(cluster0_sse_lpo_collection[i])):
    #         avg_sse_lpo_collection[i].append(
    #             (cluster0_sse_lpo_collection[i][j] + cluster1_sse_lpo_collection[i][j]) / 2
    #         )

    # rounded_alpha_range = [round(a, 4) for a in alpha_range_lasso]  # round so that csv printing looks cleaner
    # csv_table('alpha', 'p', rounded_alpha_range, p_range, avg_sse_lpo_collection, result_dir + 'lasso_lpo.csv')

    # print("lpo finished")

    # kf
    cluster0_sse_kf_collection = []
    cluster1_sse_kf_collection = []

    for a in alpha_range_lasso_kf:
        cluster0_sse_kf_alpha = []
        cluster1_sse_kf_alpha = []
        lasso_regression_model = Lasso(alpha=a)

        for k in k_range:
            cluster0_sse_kf_alpha.append(execute_regression(lasso_regression_model, kf(cluster0_x, k), cluster0_x, cluster0_y))
            cluster1_sse_kf_alpha.append(execute_regression(lasso_regression_model, kf(cluster1_x, k), cluster1_x, cluster1_y))

        cluster0_sse_kf_collection.append(cluster0_sse_kf_alpha)
        cluster1_sse_kf_collection.append(cluster1_sse_kf_alpha)
    
    avg_sse_kf_collection = []
    for i in range(len(cluster0_sse_kf_collection)):
        avg_sse_kf_collection.append([])
        for j in range(len(cluster0_sse_kf_collection[i])):
            avg_sse_kf_collection[i].append(
                (cluster0_sse_kf_collection[i][j] + cluster1_sse_kf_collection[i][j]) / 2
            )

    rounded_alpha_range = [round(a, 4) for a in alpha_range_lasso_kf]  # round so that csv printing looks cleaner
    csv_table('alpha', 'k', rounded_alpha_range, k_range, cluster0_sse_kf_collection, 'results/cluster0/lasso/lasso_kf.csv')
    csv_table('alpha', 'k', rounded_alpha_range, k_range, cluster1_sse_kf_collection, 'results/cluster1/lasso/lasso_kf.csv')
    csv_table('alpha', 'k', rounded_alpha_range, k_range, avg_sse_kf_collection, 'results/average/lasso/lasso_kf.csv')

    print("kf finished")

    # ss
    cluster0_sse_ss_collection = []
    cluster1_sse_ss_collection = []

    for a in alpha_range_lasso_ss:
        cluster0_sse_ss_alpha = []
        cluster1_sse_ss_alpha = []
        lasso_regression_model = Lasso(alpha=a)

        for n in n_range:
            cluster0_sse_ss_alpha.append(execute_regression(lasso_regression_model, ss(cluster0_x, n), cluster0_x, cluster0_y))
            cluster1_sse_ss_alpha.append(execute_regression(lasso_regression_model, ss(cluster1_x, n), cluster1_x, cluster1_y))
        
        cluster0_sse_ss_collection.append(cluster0_sse_ss_alpha)
        cluster1_sse_ss_collection.append(cluster1_sse_ss_alpha)
    
    avg_sse_ss_collection = []
    for i in range(len(cluster0_sse_ss_collection)):
        avg_sse_ss_collection.append([])
        for j in range(len(cluster0_sse_ss_collection[i])):
            avg_sse_ss_collection[i].append(
                (cluster0_sse_ss_collection[i][j] + cluster1_sse_ss_collection[i][j]) / 2
            )

    rounded_alpha_range = [round(a, 4) for a in alpha_range_lasso_ss]  # round so that csv printing looks cleaner
    csv_table('alpha', 'n', rounded_alpha_range, n_range, cluster0_sse_ss_collection, 'results/cluster0/lasso/lasso_ss.csv')
    csv_table('alpha', 'n', rounded_alpha_range, n_range, cluster1_sse_ss_collection, 'results/cluster1/lasso/lasso_ss.csv')
    csv_table('alpha', 'n', rounded_alpha_range, n_range, avg_sse_ss_collection, 'results/average/lasso/lasso_ss.csv')

    print("ss finished")


def ridge_regression(cluster0_x, cluster0_y, cluster1_x, cluster1_y):

    # loo
    cluster0_sse_loo = []
    cluster1_sse_loo = []

    for a in alpha_range_ridge_loo:
        ridge_regression_model = Ridge(alpha=a)
        cluster0_sse_loo.append(execute_regression(ridge_regression_model, loo(cluster0_x), cluster0_x, cluster0_y))
        cluster1_sse_loo.append(execute_regression(ridge_regression_model, loo(cluster1_x), cluster1_x, cluster1_y))
    
    avg_sse_loo = []
    for i in range(len(cluster0_sse_loo)):
        avg_sse_loo.append((cluster0_sse_loo[i] + cluster1_sse_loo[i])/2)

    rounded_alpha_range = [round(a, 4) for a in alpha_range_ridge_loo]  # round so that csv printing looks cleaner
    csv_column('alpha', 'sse', rounded_alpha_range, cluster0_sse_loo, 'results/cluster0/ridge/ridge_loo.csv')
    csv_column('alpha', 'sse', rounded_alpha_range, cluster1_sse_loo, 'results/cluster1/ridge/ridge_loo.csv')
    csv_column('alpha', 'sse', rounded_alpha_range, avg_sse_loo, 'results/average/ridge/ridge_loo.csv')

    print("loo finished")

    # # lpo
    # cluster0_sse_lpo_collection = []
    # cluster1_sse_lpo_collection = []

    # for a in alpha_range_ridge:
    #     cluster0_sse_lpo_alpha = []
    #     cluster1_sse_lpo_alpha = []
    #     ridge_regression_model = Ridge(alpha=a)

    #     for p in p_range:
    #         cluster0_sse_lpo_alpha.append(execute_regression(ridge_regression_model, lpo(cluster0_x, p), cluster0_x, cluster0_y))
    #         cluster1_sse_lpo_alpha.append(execute_regression(ridge_regression_model, lpo(cluster1_x, p), cluster1_x, cluster1_y))
        
    #     cluster0_sse_lpo_collection.append(cluster0_sse_lpo_alpha)
    #     cluster1_sse_lpo_collection.append(cluster1_sse_lpo_alpha)
    
    # avg_sse_lpo_collection = []
    # for i in range(len(cluster0_sse_lpo_collection)):
    #     avg_sse_lpo_collection.append([])
    #     for j in range(len(cluster0_sse_lpo_collection[i])):
    #         avg_sse_lpo_collection[i].append(
    #             (cluster0_sse_lpo_collection[i][j] + cluster1_sse_lpo_collection[i][j]) / 2
    #         )

    # rounded_alpha_range = [round(a, 4) for a in alpha_range_ridge]  # round so that csv printing looks cleaner
    # csv_table('alpha', 'p', rounded_alpha_range, p_range, avg_sse_lpo_collection, result_dir + 'ridge_lpo.csv')

    # print("lpo finished")

    # kf
    cluster0_sse_kf_collection = []
    cluster1_sse_kf_collection = []

    for a in alpha_range_ridge_kf:
        cluster0_sse_kf_alpha = []
        cluster1_sse_kf_alpha = []
        ridge_regression_model = Ridge(alpha=a)

        for k in k_range:
            cluster0_sse_kf_alpha.append(execute_regression(ridge_regression_model, kf(cluster0_x, k), cluster0_x, cluster0_y))
            cluster1_sse_kf_alpha.append(execute_regression(ridge_regression_model, kf(cluster1_x, k), cluster1_x, cluster1_y))

        cluster0_sse_kf_collection.append(cluster0_sse_kf_alpha)
        cluster1_sse_kf_collection.append(cluster1_sse_kf_alpha)
    
    avg_sse_kf_collection = []
    for i in range(len(cluster0_sse_kf_collection)):
        avg_sse_kf_collection.append([])
        for j in range(len(cluster0_sse_kf_collection[i])):
            avg_sse_kf_collection[i].append(
                (cluster0_sse_kf_collection[i][j] + cluster1_sse_kf_collection[i][j]) / 2
            )

    rounded_alpha_range = [round(a, 4) for a in alpha_range_ridge_kf]  # round so that csv printing looks cleaner
    csv_table('alpha', 'k', rounded_alpha_range, k_range, cluster0_sse_kf_collection, 'results/cluster0/ridge/ridge_kf.csv')
    csv_table('alpha', 'k', rounded_alpha_range, k_range, cluster1_sse_kf_collection, 'results/cluster1/ridge/ridge_kf.csv')
    csv_table('alpha', 'k', rounded_alpha_range, k_range, avg_sse_kf_collection, 'results/average/ridge/ridge_kf.csv')

    print("kf finished")

    # ss
    cluster0_sse_ss_collection = []
    cluster1_sse_ss_collection = []

    for a in alpha_range_ridge_ss:
        cluster0_sse_ss_alpha = []
        cluster1_sse_ss_alpha = []
        ridge_regression_model = Ridge(alpha=a)

        for n in n_range:
            cluster0_sse_ss_alpha.append(execute_regression(ridge_regression_model, ss(cluster0_x, n), cluster0_x, cluster0_y))
            cluster1_sse_ss_alpha.append(execute_regression(ridge_regression_model, ss(cluster1_x, n), cluster1_x, cluster1_y))
        
        cluster0_sse_ss_collection.append(cluster0_sse_ss_alpha)
        cluster1_sse_ss_collection.append(cluster1_sse_ss_alpha)
    
    avg_sse_ss_collection = []
    for i in range(len(cluster0_sse_ss_collection)):
        avg_sse_ss_collection.append([])
        for j in range(len(cluster0_sse_ss_collection[i])):
            avg_sse_ss_collection[i].append(
                (cluster0_sse_ss_collection[i][j] + cluster1_sse_ss_collection[i][j]) / 2
            )

    rounded_alpha_range = [round(a, 4) for a in alpha_range_ridge_ss]  # round so that csv printing looks cleaner
    csv_table('alpha', 'n', rounded_alpha_range, n_range, cluster0_sse_ss_collection, 'results/cluster0/ridge/ridge_ss.csv')
    csv_table('alpha', 'n', rounded_alpha_range, n_range, cluster1_sse_ss_collection, 'results/cluster1/ridge/ridge_ss.csv')
    csv_table('alpha', 'n', rounded_alpha_range, n_range, avg_sse_ss_collection, 'results/average/ridge/ridge_ss.csv')

    print("ss finished")


def lasso_simple(x_data, y_data):
    lasso_regression_model = Lasso()
    leave_one_out = LeaveOneOut()
    return execute_regression(lasso_regression_model, leave_one_out.split(x_data), x_data, y_data)


def ridge_simple(x_data, y_data):
    ridge_regression_model = Ridge()
    leave_one_out = LeaveOneOut()
    return execute_regression(ridge_regression_model, leave_one_out.split(x_data), x_data, y_data)


def linear_simple(x_data, y_data):
    linear_regression_model = LinearRegression()
    leave_one_out = LeaveOneOut()
    return execute_regression(linear_regression_model, leave_one_out.split(x_data), x_data, y_data)