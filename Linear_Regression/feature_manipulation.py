import numpy as np
from data import proximity

"""
We experimented with this code that removes datapoints that are close to eachoter (L1 or L2 norm distance).
However, we don't use this in the end result.
"""

def remove_duplicates(x_data):
    x_new = [[] for _ in range(len(x_data))]

    # print(f"\n\nRemoves close values, proximity = {proximity}") 
    for i in range(len(x_data)):
        unique_indices = [0]  # Initialize with the first index

        for j in range(1, len(x_data[i])):
            # TODO: L2 distance (https://weaviate.io/blog/distance-metrics-in-vector-search)
            similar = np.all(np.abs(x_data[i][j] - x_data[i][unique_indices]) > proximity)
            
            if similar:
                unique_indices.append(j)
        
        # print(f'for i = {i} unique indices are {unique_indices}')

        for element in x_data[i][unique_indices]:
            x_new[i].append(element)
    
    x_new = np.array(x_new)
    print(f'x_data: {x_data}')
    print(f'x_new: {x_new}')
    return x_new