import numpy as np
from sklearn.linear_model import LinearRegression
import statistics as sta
from data.data import x_data, y_data
from regression import linear_simple

"""
In this script we create clusters manually by creating an initial linear regression, and based on a certain metric 
(we considered 3 different ones), we decide wether or not a point should be in one cluster or the other.

This method is not very accurate, but the results can serve as a reference to test the accury of our other methods.
"""


def get_prediction(x_data, y_data):
    Linear = LinearRegression()
    Linear.fit(x_data,y_data)
    prediction = Linear.predict(x_data)
    return prediction


def evaluate_clusters(cluster0_x, cluster0_y, cluster1_x, cluster1_y):
    model_0_sse = linear_simple(cluster0_x, cluster0_y)
    model_1_sse = linear_simple(cluster1_x, cluster1_y)

    return (model_0_sse + model_1_sse) / 2


def get_median_se(y_data, prediction):
    se = (y_data - prediction)**2
    median_se = sta.median(se)
    return median_se


def get_mse(y_data, prediction):
    sse = np.sum((y_data - prediction)**2 )
    mse = sse / len(y_data)
    return mse


"""
Create clusters based on MSE
"""
def split_mse(x_data, y_data, prediction):
    
    counter_1= 0
    counter_2= 0

    model_1_x = []
    model_1_y = []
    model_2_x = []
    model_2_y = []
    
    for i in range(len(x_data)):
        point_se = (y_data[i] - prediction[i])**2
    
        if point_se > get_mse(y_data, prediction):
            model_1_x.append(x_data[i])
            model_1_y.append(y_data[i])
            counter_1 += 1
            
        else: 
            model_2_x.append(x_data[i])
            model_2_y.append(y_data[i])
            counter_2 += 1
    
    return model_1_x, model_1_y, model_2_x, model_2_y


"""
Create clusters based on median SE
"""
def split_median_se(x_data, y_data, prediction):

    counter_1= 0
    counter_2= 0

    model_1_x = []
    model_1_y = []
    model_2_x = []
    model_2_y = []

    model_1_x = []
    model_1_y = []
    model_2_x = []
    model_2_y = []
    
    for i in range(len(x_data)):
        point_se = (y_data[i] - prediction[i])**2
    
        if point_se > get_median_se(y_data, prediction):
            model_1_x.append(x_data[i])
            model_1_y.append(y_data[i])
            counter_1 += 1
            
        else: 
            model_2_x.append(x_data[i])
            model_2_y.append(y_data[i])
            counter_2 += 1
    
    return model_1_x, model_1_y, model_2_x, model_2_y


"""
Used to find the right percentage of mse to use when creating clusters based on amount of elements in each cluster.
"""
def split_percentage_mse(x_data, y_data, prediction):
    percentages = [round(num, 2) for num in np.arange(0.60, 0.81, 0.01).tolist()]

    for percentage in percentages:
        
        counter_1= 0
        counter_2= 0

        model_1_x = []
        model_1_y = []
        model_2_x = []
        model_2_y = []

        for i in range(len(x_data)):
            point_se = (y_data[i] - prediction[i])**2
        
            if point_se > get_mse(y_data, prediction):
                model_1_x.append(x_data[i])
                model_1_y.append(y_data[i])
                counter_1 += 1
                
            else: 
                model_2_x.append(x_data[i])
                model_2_y.append(y_data[i])
                counter_2 += 1
        
        print(f'For percentage {percentage}, Model 1: {counter_1}, Model_2: {counter_2}')


y_pred = get_prediction(x_data, y_data)

# split mse
model_1_x, model_1_y, model_2_x, model_2_y = split_mse(x_data, y_data, y_pred)
avg_sse = evaluate_clusters(np.array(model_1_x), 
                            np.array(model_1_y), 
                            np.array(model_2_x), 
                            np.array(model_2_y))
print(f'Split mse method: avg sse = {avg_sse}')

# split median se
model_1_x, model_1_y, model_2_x, model_2_y = split_median_se(x_data, y_data, y_pred)
avg_sse = evaluate_clusters(np.array(model_1_x), 
                            np.array(model_1_y), 
                            np.array(model_2_x), 
                            np.array(model_2_y))
print(f'Split median se method: avg sse = {avg_sse}')


split_percentage_mse(x_data, y_data, y_pred)