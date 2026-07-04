from __future__ import annotations

import numpy as np


def combine_weighted_gm_branches(branches, *, min_mass=0.0):
    """
    Combine multiple weighted Gaussian-mixture branches into one branch.

    Each input branch is:

        mass, pis, mus, Sigmas

    where:
        mass   = total probability mass of the branch
        pis    = normalized mixture weights inside the branch
        mus    = component means
        Sigmas = component covariance matrices

    Returns
    -------
    combined_mass, combined_pis, combined_mus, combined_Sigmas

    The combined pis are normalized so that:

        sum(combined_pis) = 1

    while combined_mass stores the total external branch mass.
    """
    if len(branches) == 0:
        raise ValueError("branches must contain at least one branch.")

    valid_masses = []
    valid_pis = []
    valid_mus = []
    valid_Sigmas = []

    dim = None

    for branch in branches:
        mass, pis, mus, Sigmas = branch

        mass = float(mass)
        pis = np.asarray(pis, dtype=float)
        mus = np.asarray(mus, dtype=float)
        Sigmas = np.asarray(Sigmas, dtype=float)

        if mass <= min_mass:
            continue

        if pis.ndim != 1:
            raise ValueError("Each pis must be one-dimensional.")

        if mus.ndim != 2:
            raise ValueError("Each mus must have shape (n_components, dim).")

        if Sigmas.ndim != 3:
            raise ValueError("Each Sigmas must have shape (n_components, dim, dim).")

        if len(pis) != mus.shape[0] or len(pis) != Sigmas.shape[0]:
            raise ValueError("pis, mus, and Sigmas must have the same number of components.")

        if Sigmas.shape[1] != mus.shape[1] or Sigmas.shape[2] != mus.shape[1]:
            raise ValueError("Sigmas dimensions are inconsistent with mus.")

        if len(pis) == 0:
            continue

        if dim is None:
            dim = mus.shape[1]
        elif mus.shape[1] != dim:
            raise ValueError("All branches must have the same dimension.")

        pi_sum = pis.sum()

        if pi_sum <= 0.0:
            continue

        pis = pis / pi_sum

        valid_masses.append(mass)
        valid_pis.append(pis)
        valid_mus.append(mus)
        valid_Sigmas.append(Sigmas)

    if len(valid_masses) == 0:
        raise ValueError("No valid branch with positive mass was provided.")

    total_mass = float(np.sum(valid_masses))

    weighted_pis = [
        mass * pis
        for mass, pis in zip(valid_masses, valid_pis)
    ]

    combined_pis = np.concatenate(weighted_pis, axis=0) / total_mass
    combined_mus = np.concatenate(valid_mus, axis=0)
    combined_Sigmas = np.concatenate(valid_Sigmas, axis=0)

    combined_pis = combined_pis / combined_pis.sum()

    return total_mass, combined_pis, combined_mus, combined_Sigmas