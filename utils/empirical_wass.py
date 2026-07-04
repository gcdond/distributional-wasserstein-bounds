'''
Compute empirical wasserstein between two models.
'''

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def empirical_joint_w2(X, Y1, Y2):
    """
    Empirical W2 between the joint samples (X, Y1) and (X, Y2).
    Assumes equally weighted samples.
    """
    X = np.asarray(X)
    Y1 = np.asarray(Y1)
    Y2 = np.asarray(Y2)

    if Y1.ndim == 1:
        Y1 = Y1[:, None]
    if Y2.ndim == 1:
        Y2 = Y2[:, None]

    Z1 = np.concatenate([X, Y1], axis=1)
    Z2 = np.concatenate([X, Y2], axis=1)

    cost = cdist(Z1, Z2, metric="sqeuclidean")

    row_ind, col_ind = linear_sum_assignment(cost)

    w2_squared = cost[row_ind, col_ind].mean()

    return float(np.sqrt(w2_squared))