# utils/mlp_forward.py

import numpy as np


def mlp_logits(mlp, X):
    """
    Compute sklearn MLP final linear outputs before softmax/logistic activation.

    Assumes ReLU hidden activations.
    """

    H = X

    for W, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
        H = H @ W + b
        H = np.maximum(H, 0.0)

    logits = H @ mlp.coefs_[-1] + mlp.intercepts_[-1]

    return logits