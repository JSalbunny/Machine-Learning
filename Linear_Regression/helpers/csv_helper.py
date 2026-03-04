import pandas as pd

"""
The csv helper is used to store our results in .csv files.
Depending on the methods for regression and cross-validation, there could be 0, 1 or 2 variables that we are iterating over:
    - for 0 variable, a single value can be stored in the csv
    - for 1 variable, a column can be stored in the csv
    - for 2 variables, a table can be stores in the csv

'x_param' is a string that defines the variable name of the rows ('header' in the case of storing a single value)
'y_param' is a string that defines the variable name of the columns
'x_range' contains the different values for the x_param
'y_range' contains the different values used for the y_param
'rows' is a list of lists containing the data
'output_path' is the output path of the csv file
"""

def csv_table(x_param, y_param, x_range, y_range, rows, output_path):
    df = pd.DataFrame(columns=[f'{y_param}={y}' for y in y_range])

    for i in range(len(rows)):
        df.loc[i] = rows[i]

    df.index = [f'{x_param}={x}' for x in x_range]

    # Save the DataFrame to a CSV file without index and header
    df.to_csv(output_path)


def csv_column(x_param, y_param, x_range, data, output_path):
    df = pd.DataFrame(columns=[y_param])
    
    for i in range(len(x_range)):
        df.loc[i] = [data[i]]
    
    df.index = [f'{x_param}={x}' for x in x_range]

    # Save the DataFrame to a CSV file without index and header
    df.to_csv(output_path)


def csv_value(value, header, output_path):
    df = pd.DataFrame(data=[[value]], columns=[header])

    # Save the DataFrame to a CSV file without index and header
    df.to_csv(output_path, index=False)
