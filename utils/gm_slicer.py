import numpy as np


def _slice_gmm(pis, mus, sigmas, idx):
    """
    Slice a Gaussian mixture onto selected coordinates.

    Parameters
    ----------
    pis : array-like, shape (K,)
    mus : array-like, shape (K, D)
    sigmas : list or array
        Either:
          - list of (D, D) covariance matrices
          - array of shape (K, D, D)
          - single (D, D) matrix
    idx : list[int]
        Coordinates to keep.

    Returns
    -------
    pis_new, mus_new, sigmas_new
    """
    pis = np.asarray(pis)
    mus = np.asarray(mus)
    idx = np.asarray(idx, dtype=int)

    mus_new = mus[:, idx]

    if isinstance(sigmas, np.ndarray) and sigmas.ndim == 3:
        sigmas_new = np.stack([S[np.ix_(idx, idx)] for S in sigmas], axis=0)
    elif isinstance(sigmas, np.ndarray) and sigmas.ndim == 2:
        sigmas_new = sigmas[np.ix_(idx, idx)]
    else:
        sigmas_new = [np.asarray(S)[np.ix_(idx, idx)] for S in sigmas]

    return pis, mus_new, sigmas_new


def split_joint_gm_into_two_views(
    pis,
    mus,
    sigmas,
    input_dim,
    output_dim,
    shift=1
):
    """
    Build two projected GMs from a joint GM.

    View 0:
        input coordinates + last output_dim coordinates

    View 1:
        input coordinates + the same output window shifted left by `output_dim`

    Example for D=20, input_dim=5, output_dim=3:
        view0 -> [0,1,2,3,4,17,18,19]
        view1 -> [0,1,2,3,4,14,15,16]
    Attention: shift is deprecated, needs to be removed (overwritten at the first line...).
    """
    shift=output_dim

    D = np.array(mus).shape[1]

    if input_dim <= 0 or output_dim <= 0:
        raise ValueError("input_dim and output_dim must be positive")

    if input_dim + output_dim + shift > D:
        raise ValueError(
            f"Not enough dimensions: D={D}, input_dim={input_dim}, "
            f"output_dim={output_dim}, shift={shift}"
        )

    input_idx = list(range(input_dim))

    out0_start = D - output_dim
    out0_idx = list(range(out0_start, D))

    out1_start = D - output_dim - shift
    out1_end = D - shift
    out1_idx = list(range(out1_start, out1_end))

    idx0 = input_idx + out0_idx
    idx1 = input_idx + out1_idx

    pi0, mu0, sigma0 = _slice_gmm(pis, mus, sigmas, idx0)
    pi1, mu1, sigma1 = _slice_gmm(pis, mus, sigmas, idx1)

    return pi0, mu0, sigma0, pi1, mu1, sigma1