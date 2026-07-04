from __future__ import annotations

import math
import numpy as np
from scipy.special import logsumexp

from .hard_labels_splitter import update_gaussian_with_split_truncation_no_append

def split_gm_halfspace_no_append(
    pis,
    mus,
    Sigmas,
    b_idx,
    w,
    a,
    *,
    error_tolerance=1e-4,
    cov_threshold=None,
):
    """
    Split a Gaussian mixture by the half-space:

        lower: w^T B + a <= 0
        upper: w^T B + a > 0

    No variable is appended.

    Returns
    -------
    lower_branch, upper_branch

    where each branch is:

        mass, pis, mus, Sigmas

    `mass` is the total probability of the branch.
    `pis` are normalized within the branch.
    """
    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    Sigmas = np.asarray(Sigmas, dtype=float)
    b_idx = np.asarray(b_idx, dtype=int)
    w = np.asarray(w, dtype=float)

    if pis.ndim != 1:
        raise ValueError("pis must be one-dimensional.")

    if mus.ndim != 2:
        raise ValueError("mus must have shape (n_components, dim).")

    if Sigmas.ndim != 3:
        raise ValueError("Sigmas must have shape (n_components, dim, dim).")

    if len(pis) != mus.shape[0] or len(pis) != Sigmas.shape[0]:
        raise ValueError("pis, mus, and Sigmas must have the same number of components.")

    if Sigmas.shape[1] != mus.shape[1] or Sigmas.shape[2] != mus.shape[1]:
        raise ValueError("Sigmas dimensions are inconsistent with mus.")

    if len(w) != len(b_idx):
        raise ValueError("w must have the same length as b_idx.")

    n_components = len(pis)
    d = mus.shape[1]

    mask = np.ones(d, dtype=bool)
    mask[b_idx] = False
    u_idx = np.flatnonzero(mask)

    lower_logs = []
    lower_mus = []
    lower_Sigmas = []

    upper_logs = []
    upper_mus = []
    upper_Sigmas = []

    valid_input_logs = [math.log(pi) for pi in pis if pi > 0.0]

    if len(valid_input_logs) == 0:
        raise ValueError("At least one mixture weight must be positive.")

    log_input_mass = logsumexp(valid_input_logs)

    def process_component(k):
        pi_k = pis[k]

        if pi_k <= 0.0:
            return [], []

        mu_k = mus[k]
        Sigma_k = Sigmas[k]

        lower_result, upper_result = update_gaussian_with_split_truncation_no_append(
            mu_k,
            Sigma_k,
            b_idx,
            w,
            a,
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
            u_idx=u_idx,
        )

        mu_lo, Sigma_lo, log_p_lo = lower_result
        mu_up, Sigma_up, log_p_up = upper_result

        log_pi_k = math.log(pi_k)

        lower_out = []
        upper_out = []

        if np.isfinite(log_p_lo):
            lower_out.append((log_pi_k + log_p_lo, mu_lo, Sigma_lo))

        if np.isfinite(log_p_up):
            upper_out.append((log_pi_k + log_p_up, mu_up, Sigma_up))

        return lower_out, upper_out


    for k in range(n_components):
            lower_results, upper_results = process_component(k)

            for log_pi, mu, Sigma in lower_results:
                lower_logs.append(log_pi)
                lower_mus.append(mu)
                lower_Sigmas.append(Sigma)

            for log_pi, mu, Sigma in upper_results:
                upper_logs.append(log_pi)
                upper_mus.append(mu)
                upper_Sigmas.append(Sigma)

    def build_branch(logs, branch_mus, branch_Sigmas):
        if len(logs) == 0:
            return (
                0.0,
                np.empty((0,), dtype=float),
                np.empty((0, d), dtype=float),
                np.empty((0, d, d), dtype=float),
            )

        logs = np.asarray(logs, dtype=float)
        log_branch_mass = logsumexp(logs)

        mass = float(np.exp(log_branch_mass - log_input_mass))
        pis_branch = np.exp(logs - log_branch_mass)

        mus_branch = np.stack(branch_mus, axis=0)
        Sigmas_branch = np.stack(branch_Sigmas, axis=0)

        return mass, pis_branch, mus_branch, Sigmas_branch

    lower_branch = build_branch(lower_logs, lower_mus, lower_Sigmas)
    upper_branch = build_branch(upper_logs, upper_mus, upper_Sigmas)

    if lower_branch[0] == 0.0 and upper_branch[0] == 0.0:
        raise RuntimeError("All mixture branches vanished during truncation.")

    return lower_branch, upper_branch