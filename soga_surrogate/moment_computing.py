from dataclasses import dataclass
import math
import numpy as np
from scipy.special import log_ndtr

Array = np.ndarray

def _log_standard_normal_pdf(x: float) -> float:
    return -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)
@dataclass(frozen=True)
class GaussianHalfSpaceSplit:
    """
    Moments for both:
        X | {w^T X > a}
        X | {w^T X < a}
    """
    log_prob_upper: float
    mean_upper: Array
    cov_upper: Array

    log_prob_lower: float
    mean_lower: Array
    cov_lower: Array


def truncated_gaussian_halfspace_split_moments(
    mu: Array,
    Sigma: Array,
    w: Array,
    a: float,
    *,
    var_tol: float = 1e-14,
) -> GaussianHalfSpaceSplit:
    """
    Exact first two moments of a Gaussian conditioned on both sides
    of the same half-space:

        upper: w^T X > a
        lower: w^T X < a

    This avoids recomputing shared quantities for upper/lower branches.
    """
    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    w = np.asarray(w, dtype=float)

    g = Sigma @ w
    s2 = float(w @ g)

    if s2 <= var_tol:
        proj = float(w @ mu)

        log_prob_upper = 0.0 if proj > a else -math.inf
        log_prob_lower = 0.0 if proj < a else -math.inf

        return GaussianHalfSpaceSplit(
            log_prob_upper=log_prob_upper,
            mean_upper=mu.copy(),
            cov_upper=Sigma.copy(),
            log_prob_lower=log_prob_lower,
            mean_lower=mu.copy(),
            cov_lower=Sigma.copy(),
        )

    s = math.sqrt(s2)
    alpha = (a - float(w @ mu)) / s

    log_phi = _log_standard_normal_pdf(alpha)

    log_prob_upper = float(log_ndtr(-alpha))
    log_prob_lower = float(log_ndtr(alpha))

    lam_upper = math.exp(log_phi - log_prob_upper)
    lam_lower = math.exp(log_phi - log_prob_lower)

    gg = np.outer(g, g)

    mean_upper = mu + (g / s) * lam_upper
    cov_upper = Sigma - gg * (lam_upper * (lam_upper - alpha) / s2)

    mean_lower = mu - (g / s) * lam_lower
    cov_lower = Sigma - gg * (lam_lower * (lam_lower + alpha) / s2)

    cov_upper = 0.5 * (cov_upper + cov_upper.T)
    cov_lower = 0.5 * (cov_lower + cov_lower.T)

    return GaussianHalfSpaceSplit(
        log_prob_upper=log_prob_upper,
        mean_upper=mean_upper,
        cov_upper=cov_upper,
        log_prob_lower=log_prob_lower,
        mean_lower=mean_lower,
        cov_lower=cov_lower,
    )