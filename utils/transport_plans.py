'''
Verify if a Wasserstein problems has a diagonal solution. Two pipelines: one for labels, one for logits/regressions.
For labels we look at the componentwise Wasserstein distance between each component.
For logits, we explicitly look at the transport plan and use the explicit plan as a fallback.
If the hypotheses is violated, we compute the % of the transport plan that is off-diagonal and the corresponding
transport cost.
'''

# Starting from logits.
import numpy as np
from scipy.linalg import sqrtm

def label_diag_checker(inp_pi, inp_mu, inp_sigma, threshold=1e-2):
    n_components = len(inp_pi)

    for i in range(n_components):
        for j in range(i + 1, n_components):
            mu_i = np.asarray(inp_mu[i])
            mu_j = np.asarray(inp_mu[j])
            Sigma_i = np.asarray(inp_sigma[i])
            Sigma_j = np.asarray(inp_sigma[j])

            # Fast check: only the means
            mean_term = np.sum((mu_i - mu_j) ** 2)

            if mean_term <= 2.0 + threshold:
                # Full Gaussian W2^2 term
                sqrt_Sj = sqrtm(Sigma_j)
                middle = sqrt_Sj @ Sigma_i @ sqrt_Sj
                sqrt_middle = sqrtm(middle)

                # numerical cleanup: drop tiny imaginary parts if present
                cov_term = np.trace(
                    Sigma_i + Sigma_j - 2.0 * np.real(sqrt_middle)
                )

                w2_sq = mean_term + cov_term

                if w2_sq <= 2.0 + threshold:
                    return False

    return True

# # checking the mass and cost off diagonal. 
# def offdiag_mass_cost(wstar, M):
#     '''
#     Inputs: transport plan wstar and cost matrix M.
#     '''
#     offdiag = ~np.eye(wstar.shape[0], wstar.shape[1], dtype=bool)

#     offdiag_mass = np.sum(wstar[offdiag])
#     offdiag_cost = np.sum(wstar[offdiag] * M[offdiag])

#     return float(offdiag_mass), float(offdiag_cost)
def _sqrtm_psd_stack(mats):
    evals, evecs = np.linalg.eigh(mats)
    sqrt_evals = np.sqrt(np.maximum(evals, 0.0))[..., np.newaxis, :]
    sqrt_mats = (evecs * sqrt_evals) @ evecs.swapaxes(-1, -2)
    return sqrt_mats, None

def gaussian_input_cost_matrix(mu0, mu1, S0, S1, input_dim):
    """E[||X-X'||²] for each optimal Gaussian component coupling."""
    # Slicing
    mu0 = mu0[:, :input_dim]
    mu1 = mu1[:, :input_dim]
    S0 = S0[:, :input_dim, :input_dim]
    S1 = S1[:, :input_dim, :input_dim]


    K0, d = mu0.shape
    K1 = mu1.shape[0]

    S0 = S0.reshape(K0, d, d)
    S1 = S1.reshape(K1, d, d)

    sqrtS0, _ = _sqrtm_psd_stack(S0)
    sqrtS1, _ = _sqrtm_psd_stack(S1)

    M_input = np.empty((K0, K1), dtype=np.float64)

    for i in range(K0):
        for j in range(K1):
            # Optimal orthogonal alignment for the Gaussian W2 coupling.
            U, _, Vt = np.linalg.svd(
                sqrtS0[i] @ sqrtS1[j],
                full_matrices=False,
            )
            Q = Vt.T @ U.T

            # Covariance Cov(Z0, Z1) under the same coupling used by W2.
            cross_cov = sqrtS0[i] @ Q.T @ sqrtS1[j]

            mean_diff = (
                mu0[i, :input_dim]
                - mu1[j, :input_dim]
            )

            cov_diff = (
                S0[i, :input_dim, :input_dim]
                + S1[j, :input_dim, :input_dim]
                - cross_cov[:input_dim, :input_dim]
                - cross_cov[:input_dim, :input_dim].T
            )

            value = (
                mean_diff @ mean_diff
                + np.trace(cov_diff)
            )

            M_input[i, j] = max(float(value), 0.0)

    return M_input


def offdiag_mass_cost(wstar, M_input, tol=1e-6):
    """
    input non-diagonality of the Gaussian-mixture coupling.

    A component coupling is input-diagonal iff
        E[||X-X'||²] = 0.

    Returns
    -------
    offdiag_mass:
        Total mixture mass assigned to component couplings for which
        X != X' with positive probability.

    offdiag_cost:
        Total expected squared input displacement E[||X-X'||²].
    """
    wstar = np.asarray(wstar, dtype=np.float64)
    M_input = np.asarray(M_input, dtype=np.float64)

    non_diag = M_input > tol

    offdiag_mass = np.sum(wstar[non_diag])
    offdiag_cost = np.sum(wstar[non_diag] * M_input[non_diag])

    return float(offdiag_mass), float(offdiag_cost)

def diagonal_plan_cost(pi0, pi1, M):
    """
    Cost of the forced diagonal transport plan.
    """
    pi0 = np.asarray(pi0, dtype=float)
    pi1 = np.asarray(pi1, dtype=float)
    return float(np.sum(pi0 * np.diag(M)))