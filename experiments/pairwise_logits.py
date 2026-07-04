# experiments/pairwise_logits.py

import numpy as np

from utils.mlp_forward import mlp_logits
from utils.gm_utils import sample_from_gm

# from soga.distances import wasserstein_distance_two_networks_joint

def add_mc_logits(
    population,
    input_dim,
    n_mc_samples=20000,
    random_seed=123,
    input_gm=None,
):
    if input_gm is not None:
        pis, mus, Sigmas = input_gm
        X_mc = sample_from_gm(pis, mus, Sigmas, n_samples=n_mc_samples, random_state=random_seed)
    else:
        rng = np.random.default_rng(random_seed)
        X_mc = rng.standard_normal(size=(n_mc_samples, input_dim))

    for item in population:
        item["mc_logits"] = mlp_logits(item["mlp"], X_mc)

    return X_mc, population
