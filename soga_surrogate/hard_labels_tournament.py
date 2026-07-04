"""
hard labels tournament for two models, after joint_gm_from_two_sklearn_relu_mlps.
"""

from __future__ import annotations

import numpy as np

from .hard_labels_full_splitter import split_gm_halfspace_no_append
from .hard_labels_combine import combine_weighted_gm_branches
from .gm_merger import gm_merger
from .relu_mlp_processing import append_affine_coordinates, marginalize_gm



def _prune_if_needed(pis, mus, Sigmas, n_components):
    if len(pis) > n_components:
        return gm_merger(
            pis,
            mus,
            Sigmas,
            n_components=n_components,
        )

    return pis, mus, Sigmas


def _prune_bucket_if_needed(bucket, n_components):
    mass, pis, mus, Sigmas = bucket

    pis, mus, Sigmas = _prune_if_needed(
        pis,
        mus,
        Sigmas,
        n_components,
    )

    return mass, pis, mus, Sigmas


def _keep_only_input_and_logits(pis, mus, Sigmas, metadata):
    input_dim = metadata["input_dim"]
    output_dim_1 = metadata["output_dim_1"]
    output_dim_2 = metadata["output_dim_2"]

    keep_idx = np.concatenate(
        [
            metadata["input_idx"],
            metadata["output_1_idx"],
            metadata["output_2_idx"],
        ]
    )

    pis, mus, Sigmas = marginalize_gm(
        pis,
        mus,
        Sigmas,
        keep_idx,
    )

    input_idx = np.arange(input_dim, dtype=int)

    output_1_idx = np.arange(
        input_dim,
        input_dim + output_dim_1,
        dtype=int,
    )

    output_2_idx = np.arange(
        input_dim + output_dim_1,
        input_dim + output_dim_1 + output_dim_2,
        dtype=int,
    )

    new_metadata = {
        "input_idx": input_idx,
        "output_1_idx": output_1_idx,
        "output_2_idx": output_2_idx,
        "input_dim": input_dim,
        "output_dim_1": output_dim_1,
        "output_dim_2": output_dim_2,
    }

    return pis, mus, Sigmas, new_metadata

def _append_scalar_label_to_bucket(bucket, label_value): # helper for binary labels
    mass, pis, mus, Sigmas = bucket

    current_dim = mus.shape[1]
    source_idx = np.arange(current_dim, dtype=int)

    # deterministic scalar label
    W = np.zeros((1, current_dim), dtype=float)
    b = np.array([float(label_value)], dtype=float)

    pis, mus, Sigmas = append_affine_coordinates(
        pis=pis,
        mus=mus,
        Sigmas=Sigmas,
        source_idx=source_idx,
        W=W,
        b=b,
    )

    return mass, pis, mus, Sigmas


def _binary_label_one_model(
    pis,
    mus,
    Sigmas,
    score_idx,
    n_components,
    *,
    threshold=0.0,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
):
    """
    Split once on score > threshold.
    Lower branch  -> label 0
    Upper branch  -> label 1
    """

    b_idx = np.asarray([score_idx], dtype=int)
    w = np.asarray([1.0], dtype=float)
    a = -float(threshold)

    lower_branch, upper_branch = split_gm_halfspace_no_append(
        pis,
        mus,
        Sigmas,
        b_idx=b_idx,
        w=w,
        a=a,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
    )

    labeled_branches = []

    lower_mass, lower_pis, lower_mus, lower_Sigmas = lower_branch
    if lower_mass > 0.0:
        labeled_branches.append(
            _append_scalar_label_to_bucket(
                (lower_mass, lower_pis, lower_mus, lower_Sigmas),
                0.0,
            )
        )

    upper_mass, upper_pis, upper_mus, upper_Sigmas = upper_branch
    if upper_mass > 0.0:
        labeled_branches.append(
            _append_scalar_label_to_bucket(
                (upper_mass, upper_pis, upper_mus, upper_Sigmas),
                1.0,
            )
        )

    if not labeled_branches:
        raise ValueError("Binary split produced no nonempty branches.")

    mass, pis, mus, Sigmas = combine_weighted_gm_branches(labeled_branches)

    if len(pis) > n_components:
        pis, mus, Sigmas = gm_merger(
            pis,
            mus,
            Sigmas,
            n_components=n_components,
        )

    return mass, pis, mus, Sigmas
def _hardmax_tournament_one_model(
    pis,
    mus,
    Sigmas,
    logits_idx,
    n_components,
    *,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
):
    output_dim = len(logits_idx)

    if output_dim < 2:
        raise ValueError("Hardmax tournament requires at least two output dimensions.")

    buckets = {
        0: (1.0, pis, mus, Sigmas)
    }

    for challenger in range(1, output_dim):
        new_bucket_lists = {}

        for current_winner, bucket in buckets.items():
            bucket_mass, bucket_pis, bucket_mus, bucket_Sigmas = bucket

            # condition:
            # logits[challenger] - logits[current_winner] > 0
            #
            # lower branch: current_winner stays
            # upper branch: challenger wins
            b_idx = np.asarray(
                [
                    logits_idx[current_winner],
                    logits_idx[challenger],
                ],
                dtype=int,
            )

            w = np.asarray([-1.0, 1.0], dtype=float)
            a = 0.0

            lower_branch, upper_branch = split_gm_halfspace_no_append(
                bucket_pis,
                bucket_mus,
                bucket_Sigmas,
                b_idx=b_idx,
                w=w,
                a=a,
                error_tolerance=error_tolerance,
                cov_threshold=cov_threshold,
            )

            lower_mass, lower_pis, lower_mus, lower_Sigmas = lower_branch

            if lower_mass > 0.0:
                new_bucket_lists.setdefault(current_winner, []).append(
                    (
                        bucket_mass * lower_mass,
                        lower_pis,
                        lower_mus,
                        lower_Sigmas,
                    )
                )

            upper_mass, upper_pis, upper_mus, upper_Sigmas = upper_branch

            if upper_mass > 0.0:
                new_bucket_lists.setdefault(challenger, []).append(
                    (
                        bucket_mass * upper_mass,
                        upper_pis,
                        upper_mus,
                        upper_Sigmas,
                    )
                )

        buckets = {}

        for winner, branch_list in new_bucket_lists.items():
            bucket = combine_weighted_gm_branches(branch_list)
            bucket = _prune_bucket_if_needed(bucket, n_components)
            buckets[winner] = bucket

    return buckets


def _append_one_hot_label_to_buckets(buckets, output_dim):
    labeled_branches = []

    for winner, bucket in buckets.items():
        mass, pis, mus, Sigmas = bucket

        current_dim = mus.shape[1]

        # loser = 0, winner = 1
        b = np.zeros(output_dim, dtype=float)
        b[winner] = 1.0

        W = np.zeros((output_dim, current_dim), dtype=float)
        source_idx = np.arange(current_dim, dtype=int)

        pis, mus, Sigmas = append_affine_coordinates(
            pis=pis,
            mus=mus,
            Sigmas=Sigmas,
            source_idx=source_idx,
            W=W,
            b=b,
        )

        labeled_branches.append(
            (mass, pis, mus, Sigmas)
        )

    return combine_weighted_gm_branches(labeled_branches)


def append_hard_labels_tournament_after_joint_mlp(
    pis,
    mus,
    Sigmas,
    metadata,
    n_components,
    *,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
    keep_logits=False,
    return_metadata=False,
):
    """
    Apply hard-label tournament after joint_gm_from_two_sklearn_relu_mlps.

    Input GM is expected to contain:

        [x, hidden_1, hidden_2, logits_1, logits_2]

    This function first drops hidden coordinates, then appends:

        hard_label_1
        hard_label_2

    Hard labels are one-hot encoded:

        winner = 1
        loser  = 0

    Default output:

        [x, hard_label_1, hard_label_2]

    If keep_logits=True:

        [x, logits_1, logits_2, hard_label_1, hard_label_2]
    """
    if n_components < 1:
        raise ValueError("n_components must be >= 1.")

    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    Sigmas = np.asarray(Sigmas, dtype=float)

    # --------------------------------------------------------
    # 1. Drop hidden variables
    # --------------------------------------------------------
    pis, mus, Sigmas, md = _keep_only_input_and_logits(
        pis,
        mus,
        Sigmas,
        metadata,
    )

    logits_1_idx = md["output_1_idx"]
    logits_2_idx = md["output_2_idx"]

    # --------------------------------------------------------
    # 2. Tournament for model 1
    # --------------------------------------------------------
    buckets_1 = _hardmax_tournament_one_model(
        pis,
        mus,
        Sigmas,
        logits_1_idx,
        n_components,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
    )

    mass, pis, mus, Sigmas = _append_one_hot_label_to_buckets(
        buckets_1,
        output_dim=md["output_dim_1"],
    )
    d = Sigmas.shape[-1]
    traces = np.trace(Sigmas, axis1=-2, axis2=-1)
    eps = np.maximum(1e-10, 1e-12 * traces / d)
    Sigmas += eps[:, None, None] * np.eye(d)
    pis, mus, Sigmas = _prune_if_needed(
        pis,
        mus,
        Sigmas,
        n_components,
    )

    label_1_start = md["input_dim"] + md["output_dim_1"] + md["output_dim_2"]
    label_1_idx = np.arange(
        label_1_start,
        label_1_start + md["output_dim_1"],
        dtype=int,
    )

    # --------------------------------------------------------
    # 3. Tournament for model 2
    # --------------------------------------------------------
    buckets_2 = _hardmax_tournament_one_model(
        pis,
        mus,
        Sigmas,
        logits_2_idx,
        n_components,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
    )

    mass, pis, mus, Sigmas = _append_one_hot_label_to_buckets(
        buckets_2,
        output_dim=md["output_dim_2"],
    )
    d = Sigmas.shape[-1]
    traces = np.trace(Sigmas, axis1=-2, axis2=-1)
    eps = np.maximum(1e-10, 1e-12 * traces / d)
    Sigmas += eps[:, None, None] * np.eye(d )
    pis, mus, Sigmas = _prune_if_needed(
        pis,
        mus,
        Sigmas,
        n_components,
    )

    label_2_start = label_1_start + md["output_dim_1"]
    label_2_idx = np.arange(
        label_2_start,
        label_2_start + md["output_dim_2"],
        dtype=int,
    )

    # --------------------------------------------------------
    # 4. Optionally drop logits
    # --------------------------------------------------------
    if not keep_logits:
        keep_idx = np.concatenate(
            [
                md["input_idx"],
                label_1_idx,
                label_2_idx,
            ]
        )

        pis, mus, Sigmas = marginalize_gm(
            pis,
            mus,
            Sigmas,
            keep_idx,
        )

        input_idx = np.arange(md["input_dim"], dtype=int)

        label_1_idx = np.arange(
            md["input_dim"],
            md["input_dim"] + md["output_dim_1"],
            dtype=int,
        )

        label_2_idx = np.arange(
            md["input_dim"] + md["output_dim_1"],
            md["input_dim"] + md["output_dim_1"] + md["output_dim_2"],
            dtype=int,
        )

    output_metadata = {
        "input_idx": np.arange(md["input_dim"], dtype=int),
        "label_1_idx": label_1_idx,
        "label_2_idx": label_2_idx,
        "input_dim": md["input_dim"],
        "output_dim_1": md["output_dim_1"],
        "output_dim_2": md["output_dim_2"],
        "joint_dim": mus.shape[1],
        "keep_logits": keep_logits,
    }

    if keep_logits:
        output_metadata["logits_1_idx"] = logits_1_idx
        output_metadata["logits_2_idx"] = logits_2_idx

    if return_metadata:
        return pis, mus, Sigmas, output_metadata

    return pis, mus, Sigmas


def append_binary_labels_after_joint_mlp(
    pis,
    mus,
    Sigmas,
    metadata,
    n_components,
    *,
    threshold=0.0,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
    keep_logits=False,
    return_metadata=False,
):
    """
    Binary-label pipeline.

    Assumes each model has a single final score / logit.
    Output labels are scalar:
        0 if score <= threshold
        1 if score > threshold
    """

    if n_components < 1:
        raise ValueError("n_components must be >= 1.")

    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    Sigmas = np.asarray(Sigmas, dtype=float)

    # 1) Keep only input + final scores
    pis, mus, Sigmas, md = _keep_only_input_and_logits(
        pis,
        mus,
        Sigmas,
        metadata,
    )

    # Binary path expects one scalar score per model
    if len(md["output_1_idx"]) != 1 or len(md["output_2_idx"]) != 1:
        raise ValueError(
            "Binary-label pipeline expects exactly one final score per model."
        )

    score_1_idx = int(md["output_1_idx"][0])
    score_2_idx = int(md["output_2_idx"][0])

    # 2) Label model 1
    mass, pis, mus, Sigmas = _binary_label_one_model(
        pis,
        mus,
        Sigmas,
        score_1_idx,
        n_components,
        threshold=threshold,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
    )

    d = Sigmas.shape[-1]
    traces = np.trace(Sigmas, axis1=-2, axis2=-1)
    eps = np.maximum(1e-10, 1e-12 * traces / d)
    Sigmas += eps[:, None, None] * np.eye(d)

    label_1_idx = np.array([mus.shape[1] - 1], dtype=int)

    # 3) Label model 2
    mass, pis, mus, Sigmas = _binary_label_one_model(
        pis,
        mus,
        Sigmas,
        score_2_idx,
        n_components,
        threshold=threshold,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
    )

    d = Sigmas.shape[-1]
    traces = np.trace(Sigmas, axis1=-2, axis2=-1)
    eps = np.maximum(1e-10, 1e-12 * traces / d)
    Sigmas += eps[:, None, None] * np.eye(d)

    label_2_idx = np.array([mus.shape[1] - 1], dtype=int)

    # 4) Optionally drop scores
    if not keep_logits:
        keep_idx = np.concatenate(
            [
                md["input_idx"],
                label_1_idx,
                label_2_idx,
            ]
        )

        pis, mus, Sigmas = marginalize_gm(
            pis,
            mus,
            Sigmas,
            keep_idx,
        )

        input_idx = np.arange(md["input_dim"], dtype=int)
        label_1_idx = np.arange(md["input_dim"], md["input_dim"] + 1, dtype=int)
        label_2_idx = np.arange(md["input_dim"] + 1, md["input_dim"] + 2, dtype=int)

    output_metadata = {
        "input_idx": np.arange(md["input_dim"], dtype=int),
        "label_1_idx": label_1_idx,
        "label_2_idx": label_2_idx,
        "input_dim": md["input_dim"],
        "output_dim_1": 1,
        "output_dim_2": 1,
        "joint_dim": mus.shape[1],
        "keep_logits": keep_logits,
    }

    if keep_logits:
        output_metadata["score_1_idx"] = np.array([score_1_idx], dtype=int)
        output_metadata["score_2_idx"] = np.array([score_2_idx], dtype=int)

    if return_metadata:
        return pis, mus, Sigmas, output_metadata

    return pis, mus, Sigmas

