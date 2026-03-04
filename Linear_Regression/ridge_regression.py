# import regression method
from sklearn import linear_model

# import test regression function
from execute import execute_regression

# import cross validations
from cross_validation import loo, lpo, kf, ss

# import data
from data import x_data, p_range, k_range, n_range, alpha_range_ridge

# import csv helper
from helpers.csv_helper import csv_table, csv_column, csv_value

result_dir = 'results/ridge/'

def ridge_regression():

    # loo
    sse_loo = []

    for a in alpha_range_ridge:
        ridge_regression_model = linear_model.Ridge(alpha=a)
        sse_loo.append(execute_regression(ridge_regression_model, loo(x_data)))
    
    rounded_alpha_range = [round(a, 2) for a in alpha_range_ridge]  # round so that csv printing looks cleaner
    csv_column('alpha', 'sse', rounded_alpha_range, sse_loo, result_dir + 'ridge_loo.csv')


    # lpo
    sse_lpo_collection = []

    for alpha in alpha_range_ridge:
        sse_lpo_alpha = []
        ridge_regression_model = linear_model.Ridge(alpha=alpha)

        for p in p_range:
            splitted_data = lpo(x_data, p)
            sse_lpo_alpha.append(execute_regression(ridge_regression_model, splitted_data))
        
        sse_lpo_collection.append(sse_lpo_alpha)
    
    rounded_alpha_range = [round(a, 2) for a in alpha_range_ridge]  # round so that csv printing looks cleaner
    csv_table('alpha', 'p', rounded_alpha_range, p_range, sse_lpo_collection, result_dir + 'ridge_lpo.csv')

    # kf
    sse_kf_collection = []

    for alpha in alpha_range_ridge:
        sse_kf_alpha = []
        ridge_regression_model = linear_model.Ridge(alpha=alpha)

        for k in k_range:
            splitted_data = kf(x_data, k)
            sse_kf_alpha.append(execute_regression(ridge_regression_model, splitted_data))
        
        sse_kf_collection.append(sse_kf_alpha)
    
    rounded_alpha_range = [round(a, 2) for a in alpha_range_ridge]  # round so that csv printing looks cleaner
    csv_table('alpha', 'k', rounded_alpha_range, k_range, sse_kf_collection, result_dir + 'ridge_kf.csv')

    # ss
    sse_ss_collection = []

    for alpha in alpha_range_ridge:
        sse_ss_alpha = []
        ridge_regression_model = linear_model.Ridge(alpha=alpha)

        for n in n_range:
            splitted_data = ss(x_data, n)
            sse_ss_alpha.append(execute_regression(ridge_regression_model, splitted_data))
        
        sse_ss_collection.append(sse_ss_alpha)
    
    rounded_alpha_range = [round(a, 2) for a in alpha_range_ridge]  # round so that csv printing looks cleaner
    csv_table('alpha', 'n', rounded_alpha_range, n_range, sse_ss_collection, result_dir + 'ridge_ss.csv')


ridge_regression()