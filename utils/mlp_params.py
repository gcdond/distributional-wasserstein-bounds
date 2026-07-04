# utils/mlp_params.py

import numpy as np


def get_input_output_dim_from_mlp(mlp):
    input_dim = mlp.coefs_[0].shape[0]
    output_dim = mlp.coefs_[-1].shape[1]
    return input_dim, output_dim