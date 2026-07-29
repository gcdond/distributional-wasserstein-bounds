"""
Processes two sklearn ReLUs, jointly.
"""

import numpy as np

from .splitting_operator import split_gaussian_mixture_truncation
from .gm_merger import gm_merger
from .relu_mlp_processing import append_affine_coordinates




def _extract_sklearn_relu_mlp_params(mlp, name="mlp"):
    """
    Extract weights and biases from a fitted sklearn ReLU MLP.

    sklearn stores:
        coefs_[l].shape = (n_in, n_out)

    SOGA-style code expects:
        W.shape = (n_out, n_in)
    """
    if not hasattr(mlp, "coefs_") or not hasattr(mlp, "intercepts_"):
        raise ValueError(f"{name} must be a fitted sklearn MLP with coefs_ and intercepts_.")

    if getattr(mlp, "activation", None) != "relu":
        raise ValueError(f"{name} must have activation='relu'.")

    coefs = mlp.coefs_
    intercepts = mlp.intercepts_

    if len(coefs) < 2:
        raise ValueError(f"{name} must have at least one hidden layer and one output layer.")

    hidden_weights = [W.T for W in coefs[:-1]]
    hidden_biases = [b.copy() for b in intercepts[:-1]]

    final_weight = coefs[-1].T
    final_bias = intercepts[-1].copy()

    input_dim = coefs[0].shape[0]
    output_dim = coefs[-1].shape[1]
    n_hidden_neurons = sum(W.shape[0] for W in hidden_weights)

    return {
        "hidden_weights": hidden_weights,
        "hidden_biases": hidden_biases,
        "final_weight": final_weight,
        "final_bias": final_bias,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "n_hidden_neurons": n_hidden_neurons,
    }


def _propagate_hidden_layers_joint_state(
    pis,
    mus,
    Sigmas,
    hidden_weights,
    hidden_biases,
    initial_layer_idx,
    max_components,
    error_tolerance,
    cov_threshold=None,
    name="mlp",
):
    """
    Propagate only the hidden ReLU layers of one network through the current
    joint Gaussian mixture.

    The important detail is that initial_layer_idx can point to the common
    input coordinates, even if the current GM already contains variables from
    another model.
    """
    if len(hidden_weights) != len(hidden_biases):
        raise ValueError(f"{name}: hidden_weights and hidden_biases have different lengths.")

    current_layer_idx = np.asarray(initial_layer_idx, dtype=int)
    all_hidden_idx = []

    for layer_id, (W, b) in enumerate(zip(hidden_weights, hidden_biases)):
        W = np.asarray(W, dtype=float)
        b = np.asarray(b, dtype=float)

        if W.shape[1] != len(current_layer_idx):
            raise ValueError(
                f"{name}, layer {layer_id}: W has input dimension {W.shape[1]}, "
                f"but current layer has {len(current_layer_idx)} variables."
            )

        next_layer_idx = []

        for neuron_id in range(W.shape[0]):
            pis, mus, Sigmas = split_gaussian_mixture_truncation(
                pis=pis,
                mus=mus,
                Sigmas=Sigmas,
                b_idx=current_layer_idx,
                w=W[neuron_id],
                a=b[neuron_id],
                error_tolerance=error_tolerance,
                cov_threshold=cov_threshold,
            )

            if max_components is not None and len(pis) > max_components:
                pis, mus, Sigmas = gm_merger(
                    pis,
                    mus,
                    Sigmas,
                    n_components=max_components,
                )

            new_var_idx = mus[0].shape[0] - 1
            next_layer_idx.append(new_var_idx)
            all_hidden_idx.append(new_var_idx)

        current_layer_idx = np.asarray(next_layer_idx, dtype=int)

    return pis, mus, Sigmas, current_layer_idx, np.asarray(all_hidden_idx, dtype=int)

def _find_duplicate_first_layer_neurons(p1, p2, *, atol=1e-12, rtol=1e-12):
    """
    Return mapping:
        mlp2 first-layer neuron id -> mlp1 first-layer neuron id

    A duplicated neuron has the same incoming weights and bias.
    """
    W1 = p1["hidden_weights"][0]
    b1 = p1["hidden_biases"][0]

    W2 = p2["hidden_weights"][0]
    b2 = p2["hidden_biases"][0]

    reuse = {}

    for j2 in range(W2.shape[0]):
        for j1 in range(W1.shape[0]):
            if (
                np.allclose(W2[j2], W1[j1], atol=atol, rtol=rtol)
                and np.isclose(b2[j2], b1[j1], atol=atol, rtol=rtol)
            ):
                reuse[j2] = j1
                break

    return reuse

def _propagate_first_relu_layer_with_reuse(
    pis,
    mus,
    Sigmas,
    W,
    b,
    initial_layer_idx,
    reuse_idx_by_neuron,
    max_components,
    error_tolerance,
    cov_threshold=None,
    name="mlp_first_layer",
):
    """
    Same logic as one layer of _propagate_hidden_layers_joint_state,
    except selected neurons are reused from existing coordinates.
    """

    current_layer_idx = np.asarray(initial_layer_idx, dtype=int)

    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)

    if W.shape[1] != len(current_layer_idx):
        raise ValueError(
            f"{name}: W has input dimension {W.shape[1]}, "
            f"but current layer has {len(current_layer_idx)} variables."
        )

    next_layer_idx = []
    all_hidden_idx = []

    for neuron_id in range(W.shape[0]):

        if neuron_id in reuse_idx_by_neuron:
            reused_idx = int(reuse_idx_by_neuron[neuron_id])
            next_layer_idx.append(reused_idx)
            all_hidden_idx.append(reused_idx)
            continue

        pis, mus, Sigmas = split_gaussian_mixture_truncation(
            pis=pis,
            mus=mus,
            Sigmas=Sigmas,
            b_idx=current_layer_idx,
            w=W[neuron_id],
            a=b[neuron_id],
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
        )

        if max_components is not None and len(pis) > max_components:
            pis, mus, Sigmas = gm_merger(
                pis,
                mus,
                Sigmas,
                n_components=max_components,
            )

        new_var_idx = mus[0].shape[0] - 1

        next_layer_idx.append(new_var_idx)
        all_hidden_idx.append(new_var_idx)

    return (
        pis,
        mus,
        Sigmas,
        np.asarray(next_layer_idx, dtype=int),
        np.asarray(all_hidden_idx, dtype=int),
    )

def joint_gm_from_two_sklearn_relu_mlps(
    mlp_1,
    mlp_2,
    n_components,
    input_gm=None,
    *,
    error_tolerance=1e-4,
    cov_threshold=None, #optional covariance threshold for sparse updates... ex. 1e-3
    drop_hidden_after_logits=True,
    return_metadata=False,
    keep_duplicate_first_layer_neurons=True,
):
    """
    Jointly propagate a common input Gaussian mixture through two sklearn ReLU MLPs.

    If drop_hidden_after_logits=False, the resulting joint state is:

        [x, hidden_1, output_1, hidden_2, output_2]

    If drop_hidden_after_logits=True, the resulting joint state is:

        [x, output_1, output_2]

    In the memory-light case, the function:
        1. propagates hidden ReLUs of model 1,
        2. appends logits of model 1,
        3. drops hidden neurons of model 1,
        4. propagates hidden ReLUs of model 2 using the original input coordinates,
        5. appends logits of model 2,
        6. drops hidden neurons of model 2.

    Parameters
    ----------
    mlp_1, mlp_2:
        Fitted sklearn MLPClassifier or MLPRegressor with activation='relu'.

    n_components:
        Maximum number of Gaussian mixture components kept during propagation.

    input_gm:
        Optional tuple:
            (pis, mus, Sigmas)

        If None, assumes:
            X ~ N(0, I_input_dim)

    error_tolerance:
        Passed to split_gaussian_mixture_truncation to control branch pruning.

    cov_threshold:
        Optional covariance threshold for sparse truncation updates.

    drop_hidden_after_logits:
        If True, hidden neuron coordinates are discarded as soon as the
        corresponding model logits have been appended.

    return_metadata:
        If True, also returns a dictionary containing coordinate indices.

    Returns
    -------
    pis, mus, Sigmas:
        Joint Gaussian mixture.

    Optionally:
        metadata:
            Dictionary with index blocks.
    """

    def _keep_coordinates(pis, mus, Sigmas, keep_idx):
        """
        Marginalize the GM to the selected coordinates, preserving the order
        given by keep_idx.
        """
        keep_idx = np.asarray(keep_idx, dtype=int)
        mus = mus[:, keep_idx]
        Sigmas = Sigmas[:, keep_idx][:, :, keep_idx]
        return pis, mus, Sigmas

    if n_components < 1:
        raise ValueError("n_components must be >= 1.")

    p1 = _extract_sklearn_relu_mlp_params(mlp_1, name="mlp_1")
    p2 = _extract_sklearn_relu_mlp_params(mlp_2, name="mlp_2")
    
    input_dim_1 = p1["input_dim"]
    input_dim_2 = p2["input_dim"]
    reuse_first_layer_duplicates = (
    drop_hidden_after_logits and keep_duplicate_first_layer_neurons
    )

    if reuse_first_layer_duplicates:
        first_layer_reuse = _find_duplicate_first_layer_neurons(p1, p2)
    else:
        first_layer_reuse = {}
    if input_dim_1 != input_dim_2:
        raise ValueError(
            f"The two MLPs must have the same input dimension. "
            f"Got {input_dim_1} and {input_dim_2}."
        )

    input_dim = input_dim_1

    # --------------------------------------------------------
    # Common input Gaussian mixture
    # --------------------------------------------------------
    if input_gm is None:
        pis = np.array([1.0])
        mus = np.zeros((1, input_dim), dtype=float)
        Sigmas = np.eye(input_dim, dtype=float)[None, :, :]
    else:
        pis, mus, Sigmas = input_gm

        pis = np.asarray(pis, dtype=float)
        mus = np.asarray(mus, dtype=float)
        Sigmas = np.asarray(Sigmas, dtype=float)

        if pis.shape[0] != mus.shape[0] or pis.shape[0] != Sigmas.shape[0]:
            raise ValueError("input_gm must contain pis, mus, Sigmas with the same length.")

        if mus.shape[1] != input_dim:
            raise ValueError(
                f"Input GM dimension is {mus.shape[1]}, "
                f"but both MLPs expect input dimension {input_dim}."
            )

    input_idx = np.arange(input_dim, dtype=int)

    # --------------------------------------------------------
    # 1. Propagate hidden ReLUs of model 1
    # --------------------------------------------------------
    pis, mus, Sigmas, last_hidden_1_idx, hidden_1_idx = _propagate_hidden_layers_joint_state(
        pis=pis,
        mus=mus,
        Sigmas=Sigmas,
        hidden_weights=p1["hidden_weights"],
        hidden_biases=p1["hidden_biases"],
        initial_layer_idx=input_idx,
        max_components=n_components,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
        name="mlp_1",
    )
    n_first_hidden_1 = p1["hidden_weights"][0].shape[0]
    first_hidden_1_idx = hidden_1_idx[:n_first_hidden_1]

    # --------------------------------------------------------
    # 2. Append output/logits of model 1 immediately
    # --------------------------------------------------------
    output_1_start = mus.shape[1]

    pis, mus, Sigmas = append_affine_coordinates(
        pis=pis,
        mus=mus,
        Sigmas=Sigmas,
        source_idx=last_hidden_1_idx,
        W=p1["final_weight"],
        b=p1["final_bias"],
    )

    output_1_idx = np.arange(output_1_start, mus.shape[1], dtype=int)
    # --------------------------------------------------------
    # 3. Optionally drop hidden neurons of model 1.
    #
    # If requested, keep duplicated first-layer neurons needed by model 2.
    # After this, the state is either:
    #     [x, output_1]
    # or:
    #     [x, output_1, reused first-layer neurons]
    # --------------------------------------------------------
    reuse_idx_for_mlp2_first_layer = {}

    if drop_hidden_after_logits:
        if reuse_first_layer_duplicates and first_layer_reuse:
            hidden_1_needed_old = np.array(
                sorted(
                    {
                        int(first_hidden_1_idx[j1])
                        for j1 in first_layer_reuse.values()
                    }
                ),
                dtype=int,
            )
        else:
            hidden_1_needed_old = np.array([], dtype=int)

        keep_idx = np.concatenate(
            [
                input_idx,
                output_1_idx,
                hidden_1_needed_old,
            ]
        )

        old_to_new = {
            int(old_idx): int(new_idx)
            for new_idx, old_idx in enumerate(keep_idx)
        }

        pis, mus, Sigmas = _keep_coordinates(
            pis=pis,
            mus=mus,
            Sigmas=Sigmas,
            keep_idx=keep_idx,
        )

        input_idx = np.arange(input_dim, dtype=int)

        output_1_idx = np.arange(
            input_dim,
            input_dim + p1["output_dim"],
            dtype=int,
        )

        # Map MLP2 first-layer neuron id -> new coordinate index.
        for j2, j1 in first_layer_reuse.items():
            old_idx = int(first_hidden_1_idx[j1])
            reuse_idx_for_mlp2_first_layer[j2] = old_to_new[old_idx]

        hidden_1_idx = np.array([], dtype=int)
        last_hidden_1_idx = np.array([], dtype=int)

    # --------------------------------------------------------
    # 4. Propagate hidden ReLUs of model 2.
    #
    # If duplicate first-layer neurons were kept from model 1,
    # reuse them instead of recomputing the same ReLU truncations.
    # --------------------------------------------------------
    if reuse_first_layer_duplicates and first_layer_reuse:
        pis, mus, Sigmas, first_hidden_2_idx, first_hidden_2_all_idx = (
            _propagate_first_relu_layer_with_reuse(
                pis=pis,
                mus=mus,
                Sigmas=Sigmas,
                W=p2["hidden_weights"][0],
                b=p2["hidden_biases"][0],
                initial_layer_idx=input_idx,
                reuse_idx_by_neuron=reuse_idx_for_mlp2_first_layer,
                max_components=n_components,
                error_tolerance=error_tolerance,
                cov_threshold=cov_threshold,
                name="mlp_2_first_layer",
            )
        )

        if len(p2["hidden_weights"]) > 1:
            pis, mus, Sigmas, last_hidden_2_idx, rest_hidden_2_idx = (
                _propagate_hidden_layers_joint_state(
                    pis=pis,
                    mus=mus,
                    Sigmas=Sigmas,
                    hidden_weights=p2["hidden_weights"][1:],
                    hidden_biases=p2["hidden_biases"][1:],
                    initial_layer_idx=first_hidden_2_idx,
                    max_components=n_components,
                    error_tolerance=error_tolerance,
                    cov_threshold=cov_threshold,
                    name="mlp_2_rest",
                )
            )

            hidden_2_idx = np.concatenate(
                [
                    first_hidden_2_idx,
                    rest_hidden_2_idx,
                ]
            )
        else:
            last_hidden_2_idx = first_hidden_2_idx
            hidden_2_idx = first_hidden_2_idx

    else:
        pis, mus, Sigmas, last_hidden_2_idx, hidden_2_idx = (
            _propagate_hidden_layers_joint_state(
                pis=pis,
                mus=mus,
                Sigmas=Sigmas,
                hidden_weights=p2["hidden_weights"],
                hidden_biases=p2["hidden_biases"],
                initial_layer_idx=input_idx,
                max_components=n_components,
                error_tolerance=error_tolerance,
                cov_threshold=cov_threshold,
                name="mlp_2",
            )
        )

    # --------------------------------------------------------
    # 5. Append output/logits of model 2
    # --------------------------------------------------------
    output_2_start = mus.shape[1]

    pis, mus, Sigmas = append_affine_coordinates(
        pis=pis,
        mus=mus,
        Sigmas=Sigmas,
        source_idx=last_hidden_2_idx,
        W=p2["final_weight"],
        b=p2["final_bias"],
    )

    output_2_idx = np.arange(output_2_start, mus.shape[1], dtype=int)

    # --------------------------------------------------------
    # 6. Optionally drop hidden neurons of model 2
    #
    # After this, the state is:
    #     [x, output_1, output_2]
    # --------------------------------------------------------
    if drop_hidden_after_logits:
        keep_idx = np.concatenate([input_idx, output_1_idx, output_2_idx])

        pis, mus, Sigmas = _keep_coordinates(
            pis=pis,
            mus=mus,
            Sigmas=Sigmas,
            keep_idx=keep_idx,
        )

        input_idx = np.arange(input_dim, dtype=int)

        output_1_idx = np.arange(
            input_dim,
            input_dim + p1["output_dim"],
            dtype=int,
        )

        output_2_idx = np.arange(
            input_dim + p1["output_dim"],
            input_dim + p1["output_dim"] + p2["output_dim"],
            dtype=int,
        )

        hidden_2_idx = np.array([], dtype=int)
        last_hidden_2_idx = np.array([], dtype=int)

    # --------------------------------------------------------
    # Final checks
    # --------------------------------------------------------
    if drop_hidden_after_logits:
        expected_dim = (
            input_dim
            + p1["output_dim"]
            + p2["output_dim"]
        )
    else:
        expected_dim = (
            input_dim
            + p1["n_hidden_neurons"]
            + p2["n_hidden_neurons"]
            + p1["output_dim"]
            + p2["output_dim"]
        )

    actual_dim = mus.shape[1]

    if actual_dim != expected_dim:
        raise RuntimeError(
            f"Unexpected joint GM dimension: got {actual_dim}, expected {expected_dim}."
        )

    if pis.shape[0] > n_components:
        raise RuntimeError(
            f"GM has {len(pis)} components, but expected at most {n_components}."
        )

    metadata = {
        "input_idx": input_idx,
        "hidden_1_idx": hidden_1_idx,
        "hidden_2_idx": hidden_2_idx,
        "last_hidden_1_idx": last_hidden_1_idx,
        "last_hidden_2_idx": last_hidden_2_idx,
        "output_1_idx": output_1_idx,
        "output_2_idx": output_2_idx,
        "input_dim": input_dim,
        "hidden_dim_1": 0 if drop_hidden_after_logits else p1["n_hidden_neurons"],
        "hidden_dim_2": 0 if drop_hidden_after_logits else p2["n_hidden_neurons"],
        "output_dim_1": p1["output_dim"],
        "output_dim_2": p2["output_dim"],
        "joint_dim": expected_dim,
        "drop_hidden_after_logits": drop_hidden_after_logits,
    }

    if return_metadata:
        return pis, mus, Sigmas, metadata

    return pis, mus, Sigmas