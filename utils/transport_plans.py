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

# checking the mass and cost off diagonal. 
def offdiag_mass_cost(wstar, M):
    '''
    Inputs: transport plan wstar and cost matrix M.
    '''
    offdiag = ~np.eye(wstar.shape[0], wstar.shape[1], dtype=bool)

    offdiag_mass = np.sum(wstar[offdiag])
    offdiag_cost = np.sum(wstar[offdiag] * M[offdiag])

    return float(offdiag_mass), float(offdiag_cost)


def diagonal_plan_cost(pi0, pi1, M):
    """
    Cost of the forced diagonal transport plan.
    """
    pi0 = np.asarray(pi0, dtype=float)
    pi1 = np.asarray(pi1, dtype=float)
    return float(np.sum(pi0 * np.diag(M)))