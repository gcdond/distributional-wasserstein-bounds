import numpy as np


def append_affine_coordinates(pis, mus, Sigmas, source_idx, W, b):
    """
    Append y = W @ X[source_idx] + b to the current joint Gaussian mixture.

    Current state:
        X in R^d

    New state:
        [X, y] in R^{d+m}
    """
    pis = np.asarray(pis, dtype=float)
    source_idx = np.asarray(source_idx, dtype=int)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)

    mus_arr = np.asarray(mus, dtype=float)
    Sigmas_arr = np.asarray(Sigmas, dtype=float)

    d_old = mus_arr.shape[1]
    m = W.shape[0]

    mu_source = mus_arr[:, source_idx]
    mu_y = mu_source @ W.T + b

    Sigma_all_source = Sigmas_arr[:, :, source_idx]
    Sigma_xy = Sigma_all_source @ W.T

    Sigma_source_source = Sigmas_arr[:, source_idx[:, None], source_idx[None, :]]
    Sigma_yy = np.einsum("ij,kjl,ml->kim", W, Sigma_source_source, W)

    mu_new = np.empty((mus_arr.shape[0], d_old + m), dtype=float)
    Sigma_new = np.empty((mus_arr.shape[0], d_old + m, d_old + m), dtype=float)

    mu_new[:, :d_old] = mus_arr
    mu_new[:, d_old:] = mu_y

    Sigma_new[:, :d_old, :d_old] = Sigmas_arr
    Sigma_new[:, :d_old, d_old:] = Sigma_xy
    Sigma_new[:, d_old:, :d_old] = np.swapaxes(Sigma_xy, 1, 2)
    Sigma_new[:, d_old:, d_old:] = Sigma_yy

    Sigma_new = 0.5 * (Sigma_new + np.swapaxes(Sigma_new, 1, 2))

    return pis, mu_new, Sigma_new


def marginalize_gm(pis, mus, Sigmas, idx):
    """
    Keep only selected coordinates.
    Useful only if you explicitly want to discard the joint state, you can view it as a garbage collector. 
    """
    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    Sigmas = np.asarray(Sigmas, dtype=float)
    idx = np.asarray(idx, dtype=int)

    mus_new = mus[:, idx]
    Sigmas_new = Sigmas[:, idx[:, None], idx[None, :]]

    return pis, mus_new, Sigmas_new

