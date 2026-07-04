
#################
### Adapted from Delon, Desolneux, A Wasserstein-type distance in the space of Gaussian Mixture Models, 2019, https://github.com/judelo/gmmot
#################
import numpy as np
import ot

def _symmetrize(A):
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def _sqrtm_psd_stack(S, eps=1e-12):
    """
    Batched square root for symmetric PSD matrices using eigendecomposition.

    Parameters
    ----------
    S : array, shape (K, d, d)
        Symmetric PSD matrices.
    eps : float
        Eigenvalue floor for numerical stability.

    Returns
    -------
    sqrtS : array, shape (K, d, d)
        Matrix square roots.
    trS : array, shape (K,)
        Traces of the original matrices.
    """
    S = np.asarray(S, dtype=np.float64)
    S = _symmetrize(S)

    # Batched eigendecomposition
    evals, evecs = np.linalg.eigh(S)
    evals = np.clip(evals, eps, None)

    # trace(S) = sum eigenvalues
    trS = evals.sum(axis=1)

    # Build sqrt(S) = Q diag(sqrt(evals)) Q^T
    sqrt_evals = np.sqrt(evals)
    sqrtS = (evecs * sqrt_evals[:, None, :]) @ np.swapaxes(evecs, -1, -2)

    return sqrtS, trS


def _pairwise_sqeuclidean(mu0, mu1):
    """
    Pairwise squared Euclidean distances between rows of mu0 and mu1.
    """
    mu0 = np.asarray(mu0, dtype=np.float64)
    mu1 = np.asarray(mu1, dtype=np.float64)

    n0 = np.sum(mu0**2, axis=1)[:, None]
    n1 = np.sum(mu1**2, axis=1)[None, :]
    D = n0 + n1 - 2.0 * (mu0 @ mu1.T)
    return np.maximum(D, 0.0)  # numerical guard



def GW2_fast(pi0, pi1, mu0, mu1, S0, S1, return_plan=True, reg=None, block_size=32, return_M=False):
    pi0 = np.asarray(pi0, dtype=np.float64)
    pi1 = np.asarray(pi1, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    mu1 = np.asarray(mu1, dtype=np.float64)
    S0 = np.asarray(S0, dtype=np.float64)
    S1 = np.asarray(S1, dtype=np.float64)

    K0, d0 = mu0.shape
    K1, d1 = mu1.shape
    if d0 != d1:
        raise ValueError("mu0 and mu1 must have the same feature dimension")
    d = d0

    S0 = S0.reshape(K0, d, d)
    S1 = S1.reshape(K1, d, d)

    def cross_trace_block(A_sqrt, S_block):
        X = np.einsum("ab,nbc,cd->nad", A_sqrt, S_block, A_sqrt, optimize=True)
        X = 0.5 * (X + np.swapaxes(X, 1, 2))
        eigvals = np.linalg.eigvalsh(X)
        return np.sum(np.sqrt(np.clip(eigvals, 0.0, None)), axis=1)

    sqrtS0, trS0 = _sqrtm_psd_stack(S0)
    sqrtS1, trS1 = _sqrtm_psd_stack(S1)

    M_mean = _pairwise_sqeuclidean(mu0, mu1)

    cross = np.empty((K0, K1), dtype=np.float64)

    if K0 <= K1:
        for i in range(K0):
            row = np.empty(K1, dtype=np.float64)
            for start in range(0, K1, block_size):
                stop = min(start + block_size, K1)
                row[start:stop] = cross_trace_block(sqrtS0[i], S1[start:stop])
            cross[i] = row
    else:
        for j in range(K1):
            col = np.empty(K0, dtype=np.float64)
            for start in range(0, K0, block_size):
                stop = min(start + block_size, K0)
                col[start:stop] = cross_trace_block(sqrtS1[j], S0[start:stop])
            cross[:, j] = col

    M = M_mean + trS0[:, None] + trS1[None, :] - 2.0 * cross
    M = np.maximum(M, 0.0)

    if reg is None:
        if return_plan:
            wstar = ot.emd(pi0, pi1, M)
            cost = float(np.sum(wstar * M))
            return (wstar, cost, M) if return_M else (wstar, cost)

        cost = float(ot.emd2(pi0, pi1, M))
        return (cost, M) if return_M else cost

    if return_plan:
        wstar = ot.sinkhorn(pi0, pi1, M, reg=reg)
        cost = float(np.sum(wstar * M))
        return (wstar, cost, M) if return_M else (wstar, cost)

    cost = float(ot.sinkhorn2(pi0, pi1, M, reg=reg))
    return (cost, M) if return_M else cost