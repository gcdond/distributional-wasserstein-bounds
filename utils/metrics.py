# utils/metrics.py

import numpy as np


def accuracy_difference(acc_a, acc_b):
    return abs(acc_a - acc_b)


def disagreement_rate(pred_a, pred_b):
    return float(np.mean(pred_a != pred_b))
