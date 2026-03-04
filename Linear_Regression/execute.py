# import cross-validators
from sklearn.model_selection import KFold, LeaveOneOut, LeavePOut, ShuffleSplit

# import data
from data import x_data, y_data

# import regression methods
from sklearn.metrics import mean_squared_error
import numpy as np

# function used to evaluate the regression method on the splitted data, returns the sum of squared errors
def execute_regression(regression, splitted_data):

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