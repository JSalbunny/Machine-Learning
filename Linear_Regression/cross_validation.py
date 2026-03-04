from sklearn.model_selection import LeaveOneOut, LeavePOut, KFold, ShuffleSplit

"""
This script contains 4 types of cross-validation that we used in the project.
"""

# Leave one out
def loo(data):
    leave_one_out = LeaveOneOut()
    return leave_one_out.split(data)

# Leave p out
def lpo(data, p):
    leave_p_out = LeavePOut(p)
    return leave_p_out.split(data)

# k-fold
def kf(data, k):
    k_fold = KFold(n_splits=k, shuffle=True, random_state=42)
    return k_fold.split(data)

# Shuffle split (also known as Monte Carlo)
def ss(data, n):
    shuffle_split = ShuffleSplit(test_size=n, random_state=42)
    return shuffle_split.split(data)
