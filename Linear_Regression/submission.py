# import lasso regression method
from sklearn import linear_model

# import data
from data import x_test_data, x_data, y_data

# import numpy
import numpy as np

"""
This script creates the prediction based on the large test set.
Based on the analysis of our results, we are picking the Lasso model with alpha = 0.087
"""

def execute_regression():
    # create Lasso regression model
    lasso_regression_model = linear_model.Lasso(alpha=0.087)

    # fit model to training set
    lasso_regression_model.fit(x_data, y_data)

    # make prediction of test set
    y_prediction = lasso_regression_model.predict(x_test_data)

    # save result
    np.save('Y_test_regression1.npy', y_prediction)

execute_regression()
