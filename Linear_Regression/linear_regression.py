# import regression method
from sklearn import linear_model

# import test regression function
from execute import execute_regression

# import cross validations
from cross_validation import loo, lpo, kf, ss

# import data
from data import x_data, p_range, k_range, n_range

# import csv helper
from helpers.csv_helper import csv_table, csv_column, csv_value

result_dir = 'results/linreg/'

def linear_regression():
    linear_regression_model = linear_model.LinearRegression()

    # loo
    splitted_data = loo(x_data)
    sse_loo = execute_regression(linear_regression_model, splitted_data)
    csv_value(sse_loo, 'sse', result_dir + 'linreg_loo.csv')

    # lpo
    lpo_sse = []
    for p in p_range:
        splitted_data = lpo(x_data, p)
        lpo_sse.append(execute_regression(linear_regression_model, splitted_data))
    csv_column('p', 'sse', p_range, lpo_sse, result_dir + 'linreg_lpo.csv')

    # kf
    kf_sse = []
    for k in k_range:
        splitted_data = kf(x_data, k)
        kf_sse.append(execute_regression(linear_regression_model, splitted_data))
    csv_column('k', 'sse', k_range, kf_sse, result_dir + 'linreg_kf.csv')

    # ss
    ss_sse = []
    for n in n_range:
        splitted_data = ss(x_data, n)
        ss_sse.append(execute_regression(linear_regression_model, splitted_data))
    csv_column('n', 'sse', n_range, ss_sse, result_dir + 'linreg_ss.csv')


linear_regression()