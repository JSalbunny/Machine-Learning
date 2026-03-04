# import regression method
from sklearn import linear_model

# import test regression function
from execute import execute_regression

# import cross validations
from cross_validation import loo, lpo, kf, ss

# import data
from data import x_data, p_range, k_range, n_range, alpha_range_lasso, alpha_range_elasticnet, l1_range_elasticnet

# import csv helper
from helpers.csv_helper import csv_table, csv_column, csv_value
 
# import pandas
import pandas as pd

"""
For elastic-net, we can get up to 3 variables that we iterate over. For that reason, the results are not 
saved in a csv. We just store them in python and find the best hyper parameters from that list.

Elastic-net takes longer to compute that the other methods. For leave-p-out, the execution time is so bad
that this method is not further considered.
"""

result_dir = 'results/lasso/'

def elasticnet_regression():

    # loo
    sse_loo = []
    a_loo = []
    l_loo = []

    for a in alpha_range_elasticnet:
        for l in l1_range_elasticnet:
            elasticnet_regression_model = linear_model.ElasticNet(alpha=a, l1_ratio=l, random_state=42)
            sse = execute_regression(elasticnet_regression_model, loo(x_data))
            sse_loo.append(sse)
            a_loo.append(a)
            l_loo.append(l)

    min_index = pd.Series(sse_loo).idxmin()
    
    print("Elastic-net loo results:")
    print(f'sse: {sse_loo[min_index]}')
    print(f'alpha: {a_loo[min_index]}')
    print(f'l1: {l_loo[min_index]}')

    """
    Leave p out takes extremely long to compute, even for p=2. The results are also really bad, which is why
    this method is not further considered.
    """
    # # lpo
    # sse_lpo = []
    # a_lpo = []
    # l_lpo = []
    # p_lpo = []

    # for a in alpha_range_elasticnet:
    #     for l in l1_range_elasticnet:
    #         # for the sake of execution time we only test for p = 2
    #         p = 2

    #         elasticnet_regression_model = linear_model.ElasticNet(alpha=a, l1_ratio=l, random_state=42)
    #         sse = execute_regression(elasticnet_regression_model, lpo(x_data, p))
    #         sse_lpo.append(sse)
    #         a_lpo.append(a)
    #         l_lpo.append(l)
    #         p_lpo.append(p)

    # min_index = pd.Series(sse_lpo).idxmin()
    
    # print("Elastic-net lpo results:")
    # print(f'sse: {sse_lpo[min_index]}')
    # print(f'alpha: {a_lpo[min_index]}')
    # print(f'l1: {l_lpo[min_index]}')
    # print(f'p: {p}')

    # kf
    sse_kf = []
    a_kf = []
    l_kf = []

    for a in alpha_range_elasticnet:
        for l in l1_range_elasticnet:
            # Based on experience with the other regression models, k=15 always performs best.
            # We don't consider other values for k in this case because that would result in a too large execution time
            k = 15  

            elasticnet_regression_model = linear_model.ElasticNet(alpha=a, l1_ratio=l, random_state=42)
            sse = execute_regression(elasticnet_regression_model, kf(x_data, k))
            sse_kf.append(sse)
            a_kf.append(a)
            l_kf.append(l)
    
    min_index = pd.Series(sse_kf).idxmin()
    
    print("Elastic-net kf results:")
    print(f'sse: {sse_kf[min_index]}')
    print(f'alpha: {a_kf[min_index]}')
    print(f'l1: {l_kf[min_index]}')
    print(f'k: {k}')

    # ss
    sse_ss = []
    a_ss = []
    l_ss = []

    for a in alpha_range_elasticnet:
        for l in l1_range_elasticnet:
            # Based on experience with the other regression models, n=1 always performs best.
            # We don't consider other values for n in this case because that would result in a too large execution time
            n = 1 

            elasticnet_regression_model = linear_model.ElasticNet(alpha=a, l1_ratio=l, random_state=42)
            sse = execute_regression(elasticnet_regression_model, ss(x_data, n))
            sse_ss.append(sse)
            a_ss.append(a)
            l_ss.append(l)
    
    min_index = pd.Series(sse_ss).idxmin()
    
    print("Elastic-net ss results:")
    print(f'sse: {sse_ss[min_index]}')
    print(f'alpha: {a_ss[min_index]}')
    print(f'l1: {l_ss[min_index]}')
    print(f'n: {n}')


elasticnet_regression()