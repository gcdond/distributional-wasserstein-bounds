# utils/pruning.py

import copy
import numpy as np


def get_hidden_neurons(mlp):
    """
    Returns all hidden neurons as:

        (hidden_layer_index, neuron_index)
    """

    neurons = []

    for layer_idx, W in enumerate(mlp.coefs_[:-1]):
        width = W.shape[1]

        for neuron_idx in range(width):
            neurons.append((layer_idx, neuron_idx))

    return neurons


def prune_neurons_inplace(mlp, neurons_to_prune):
    """
    Structured neuron pruning.

    For hidden neuron j in hidden layer l:
        - zero incoming weights
        - zero bias
        - zero outgoing weights
    """

    for layer_idx, neuron_idx in neurons_to_prune:
        mlp.coefs_[layer_idx][:, neuron_idx] = 0.0
        mlp.intercepts_[layer_idx][neuron_idx] = 0.0
        mlp.coefs_[layer_idx + 1][neuron_idx, :] = 0.0

    return mlp


def make_random_pruned_model(
    base_mlp,
    rng,
    min_pruned=1,
    max_pruned=None,
):
    """
    Create one randomly pruned copy of base_mlp.
    """

    neurons = get_hidden_neurons(base_mlp)
    total_neurons = len(neurons)

    if total_neurons <= 1:
        raise ValueError("Need at least two hidden neurons to prune randomly.")

    if max_pruned is None:
        max_pruned = total_neurons - 1

    max_pruned = min(max_pruned, total_neurons - 1)

    if min_pruned < 0:
        raise ValueError("min_pruned must be non-negative")

    if min_pruned > max_pruned:
        raise ValueError("min_pruned cannot be greater than max_pruned")

    n_pruned_model = int(rng.integers(min_pruned, max_pruned + 1))

    chosen_idx = rng.choice(
        total_neurons,
        size=n_pruned_model,
        replace=False,
    )

    neurons_to_prune = [neurons[i] for i in chosen_idx]

    pruned_mlp = copy.deepcopy(base_mlp)
    prune_neurons_inplace(pruned_mlp, neurons_to_prune)

    return pruned_mlp, neurons_to_prune


def sort_first_hidden_layer_by_magnitude(mlp):
    """
    Sort the neurons of the first hidden layer by decreasing magnitude.

    Magnitude:
        sum(abs(incoming weights)) + abs(bias)
    """

    if len(mlp.coefs_) < 2:
        raise ValueError("MLP must have at least one hidden layer.")

    sorted_mlp = copy.deepcopy(mlp)

    W_in = sorted_mlp.coefs_[0]
    b_hidden = sorted_mlp.intercepts_[0]

    magnitudes = np.sum(np.abs(W_in), axis=0) + np.abs(b_hidden)
    sorted_indices = np.argsort(-magnitudes)

    sorted_mlp.coefs_[0] = W_in[:, sorted_indices]
    sorted_mlp.intercepts_[0] = b_hidden[sorted_indices]
    sorted_mlp.coefs_[1] = sorted_mlp.coefs_[1][sorted_indices, :]

    return sorted_mlp, sorted_indices