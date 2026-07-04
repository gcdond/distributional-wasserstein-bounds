"""
split a gaussian, does not append any variable, useful for hard labels tournament
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .moment_computing import truncated_gaussian_halfspace_split_moments

def _solve_symmetric_psd_system(a, b, *, jitter=1e-12, max_tries=5):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = 0.5 * (a + a.T)

    try:
        c_factor, lower = cho_factor(a, lower=True, check_finite=False)
        return cho_solve((c_factor, lower), b, check_finite=False)
    except np.linalg.LinAlgError:
        pass

    eye = np.eye(a.shape[0], dtype=float)

    for attempt in range(max_tries):
        try:
            a_jittered = a + eye * (jitter * (10.0**attempt))
            c_factor, lower = cho_factor(a_jittered, lower=True, check_finite=False)
            return cho_solve((c_factor, lower), b, check_finite=False)
        except np.linalg.LinAlgError:
            continue

    return np.linalg.pinv(a) @ b


def _select_active_indices(b_idx, Sigma, cov_threshold):
    if cov_threshold is None:
        return None

    if cov_threshold < 0.0:
        raise ValueError("cov_threshold must be >= 0.")

    Sigma = np.asarray(Sigma, dtype=float)
    b_idx = np.asarray(b_idx, dtype=int)

    connected = np.any(np.abs(Sigma[:, b_idx]) > cov_threshold, axis=1)
    active_idx = np.flatnonzero(connected)
    active_idx = np.unique(np.concatenate([active_idx, b_idx]))

    return active_idx


def _update_gaussian_with_split_truncation_no_append_full(
    mu,
    Sigma,
    b_idx,
    w,
    a,
    *,
    error_tolerance=1e-4,
    u_idx=None,
):
    """
    Split one Gaussian by the affine condition:

        upper: w^T B + a > 0
        lower: w^T B + a <= 0

    No variable is appended.

    Returns
    -------
    lower_result, upper_result

    where each result is:

        mu_branch, Sigma_branch, log_prob_branch
    """
    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    w = np.asarray(w, dtype=float)
    b_idx = np.asarray(b_idx, dtype=int)

    n = mu.shape[0]

    if u_idx is None:
        mask = np.ones(n, dtype=bool)
        mask[b_idx] = False
        u_idx = np.flatnonzero(mask)

    mu_u = mu[u_idx]
    mu_b = mu[b_idx]

    S_uu = Sigma[np.ix_(u_idx, u_idx)]
    S_ub = Sigma[np.ix_(u_idx, b_idx)]
    S_bb = Sigma[np.ix_(b_idx, b_idx)]

    split = truncated_gaussian_halfspace_split_moments(
        mu_b,
        S_bb,
        w,
        -a,
    )

    log_tol = math.log(error_tolerance)

    # --------------------------------------------------------
    # Negligible upper branch:
    #   all mass stays in lower branch.
    # --------------------------------------------------------
    if split.log_prob_upper < log_tol:
        lower_result = mu.copy(), Sigma.copy(), 0.0
        upper_result = mu.copy(), Sigma.copy(), -math.inf
        return lower_result, upper_result

    # --------------------------------------------------------
    # Negligible lower branch:
    #   all mass goes to upper branch.
    # --------------------------------------------------------
    if split.log_prob_lower < log_tol:
        lower_result = mu.copy(), Sigma.copy(), -math.inf
        upper_result = mu.copy(), Sigma.copy(), 0.0
        return lower_result, upper_result

    # --------------------------------------------------------
    # Normal split
    # --------------------------------------------------------
    R = _solve_symmetric_psd_system(S_bb, S_ub.T).T

    def build_branch(mu_b_new, S_bb_new):
        mu_u_new = mu_u + R @ (mu_b_new - mu_b)
        S_uu_new = S_uu + R @ (S_bb_new - S_bb) @ R.T
        S_ub_new = R @ S_bb_new

        mu_new = np.empty(n, dtype=float)
        Sigma_new = np.empty((n, n), dtype=float)

        mu_new[u_idx] = mu_u_new
        mu_new[b_idx] = mu_b_new

        Sigma_new[np.ix_(u_idx, u_idx)] = S_uu_new
        Sigma_new[np.ix_(u_idx, b_idx)] = S_ub_new
        Sigma_new[np.ix_(b_idx, u_idx)] = S_ub_new.T
        Sigma_new[np.ix_(b_idx, b_idx)] = S_bb_new

        Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)

        return mu_new, Sigma_new

    mu_upper, Sigma_upper = build_branch(
        split.mean_upper,
        split.cov_upper,
    )

    mu_lower, Sigma_lower = build_branch(
        split.mean_lower,
        split.cov_lower,
    )

    lower_result = mu_lower, Sigma_lower, split.log_prob_lower
    upper_result = mu_upper, Sigma_upper, split.log_prob_upper

    return lower_result, upper_result


def update_gaussian_with_split_truncation_no_append(
    mu,
    Sigma,
    b_idx,
    w,
    a,
    *,
    error_tolerance=1e-4,
    cov_threshold=None,
    u_idx=None,
):
    """
    Split one Gaussian by:

        upper: w^T B + a > 0
        lower: w^T B + a <= 0

    No variable is appended.

    If cov_threshold is provided, only variables sufficiently correlated with
    b_idx are updated.

    Returns
    -------
    lower_result, upper_result

    where each result is:

        mu_branch, Sigma_branch, log_prob_branch
    """
    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    b_idx = np.asarray(b_idx, dtype=int)

    active_idx = _select_active_indices(b_idx, Sigma, cov_threshold)

    if active_idx is None or active_idx.size == mu.shape[0]:
        return _update_gaussian_with_split_truncation_no_append_full(
            mu,
            Sigma,
            b_idx,
            w,
            a,
            error_tolerance=error_tolerance,
            u_idx=u_idx,
        )

    active_idx = np.asarray(active_idx, dtype=int)
    index_map = {idx: pos for pos, idx in enumerate(active_idx)}
    b_idx_local = np.asarray([index_map[idx] for idx in b_idx], dtype=int)

    mu_active = mu[active_idx]
    Sigma_active = Sigma[np.ix_(active_idx, active_idx)]

    lower_active, upper_active = _update_gaussian_with_split_truncation_no_append_full(
        mu_active,
        Sigma_active,
        b_idx_local,
        w,
        a,
        error_tolerance=error_tolerance,
        u_idx=None,
    )

    def embed_branch(mu_active_new, Sigma_active_new):
        mu_new = mu.copy()
        Sigma_new = Sigma.copy()

        mu_new[active_idx] = mu_active_new
        Sigma_new[np.ix_(active_idx, active_idx)] = Sigma_active_new

        Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)

        return mu_new, Sigma_new

    mu_lower_active, Sigma_lower_active, log_p_lower = lower_active
    mu_upper_active, Sigma_upper_active, log_p_upper = upper_active

    mu_lower, Sigma_lower = embed_branch(mu_lower_active, Sigma_lower_active)
    mu_upper, Sigma_upper = embed_branch(mu_upper_active, Sigma_upper_active)

    lower_result = mu_lower, Sigma_lower, log_p_lower
    upper_result = mu_upper, Sigma_upper, log_p_upper

    return lower_result, upper_result