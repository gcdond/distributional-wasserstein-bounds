"""Gaussian mixture helpers shared by SOGA and Monte Carlo paths."""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from sklearn.mixture import GaussianMixture




def fit_gaussian_mixture_from_labels(X, y, reg_covar=1e-6):
    """Fit a Gaussian mixture by estimating one Gaussian per unique label in `y`.

    Returns (weights, means, covariances) where weights sum to 1.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows/samples.")

    labels, counts = np.unique(y, return_counts=True)
    K = labels.shape[0]
    d = X.shape[1]

    weights = counts.astype(float) / float(np.sum(counts))
    mus = np.empty((K, d), dtype=float)
    covs = np.empty((K, d, d), dtype=float)

    for i, lab in enumerate(labels):
        mask = (y == lab)
        Xi = X[mask]
        mus[i] = np.mean(Xi, axis=0)
        if Xi.shape[0] <= 1:
            cov = np.zeros((d, d), dtype=float)
        else:
            cov = np.cov(Xi, rowvar=False)
            if cov.shape != (d, d):
                cov = np.reshape(cov, (d, d))
        # regularize
        cov = 0.5 * (cov + cov.T)
        traces = np.trace(cov)
        eps = np.maximum(1e-10, 1e-8 * traces / max(1, d))
        cov += eps * np.eye(d)
        cov += reg_covar * np.eye(d)
        covs[i] = cov

    return weights, mus, covs


def sample_from_gm(pis, mus, Sigmas, n_samples, random_state=None):
    """Sample X ~ sum_k pi_k N(mu_k, Sigma_k)."""
    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    Sigmas = np.asarray(Sigmas, dtype=float)

    if mus.ndim != 2:
        raise ValueError(f"mus must be 2D, got shape {mus.shape}.")
    if Sigmas.ndim != 3:
        raise ValueError(f"Sigmas must be 3D, got shape {Sigmas.shape}.")
    if pis.ndim != 1:
        raise ValueError(f"pis must be 1D, got shape {pis.shape}.")
    if not (len(pis) == mus.shape[0] == Sigmas.shape[0]):
        raise ValueError("pis, mus, Sigmas must have the same number of components.")
    if n_samples < 0:
        raise ValueError("n_samples must be >= 0.")
    if len(pis) == 0:
        raise ValueError("The Gaussian mixture must contain at least one component.")

    total_weight = float(np.sum(pis))
    if not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Gaussian mixture weights must sum to a positive finite value.")

    weights = pis / total_weight
    rng = np.random.default_rng(random_state)
    component_ids = rng.choice(len(weights), size=n_samples, p=weights)

    X = np.empty((n_samples, mus.shape[1]), dtype=float)
    for component_id in range(len(weights)):
        mask = component_ids == component_id
        count = int(np.sum(mask))
        if count == 0:
            continue
        X[mask] = rng.multivariate_normal(
            mean=mus[component_id],
            cov=Sigmas[component_id],
            size=count,
            check_valid="warn",
            method="svd",
        )

    return X




def fit_gaussian_mixture_sensitivity(
    X,
    n_components,
    reg_covar=1e-5,
    high_dim_threshold=40,
    random_state=0,
):
    """
    Fit a global Gaussian mixture to X.

    If input dimension <= high_dim_threshold:
        use sklearn GaussianMixture EM.

    If input dimension > high_dim_threshold:
        use MiniBatchKMeans, then estimate one Gaussian per cluster.

    Returns:
        weights, means, covariances
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}.")

    n_samples, d = X.shape

    if n_components < 1:
        raise ValueError("n_components must be >= 1.")

    if n_components > n_samples:
        raise ValueError("n_components cannot exceed number of samples.")

    # Low-dimensional case: standard EM-GMM
    if d <= high_dim_threshold:
        with threadpool_limits(limits=8):

            gm = GaussianMixture(
                n_components=n_components,
                covariance_type="full",
                reg_covar=reg_covar,
                random_state=random_state,
                n_init=3,
            )
            gm.fit(X)

        weights = gm.weights_
        means = gm.means_
        covs = gm.covariances_

        return weights, means, covs

    # High-dimensional case: quick clustering + empirical Gaussians
    print("starting minibatch kmeans for high dimensions")
    with threadpool_limits(limits=8):

        kmeans = MiniBatchKMeans(
            n_clusters=n_components,
            random_state=random_state,
            batch_size=1024,
            n_init="auto",
        )
        print("fitting...")
        labels = kmeans.fit_predict(X)
        print("kmeans completed")

    weights = np.empty(n_components, dtype=float)
    means = np.empty((n_components, d), dtype=float)
    covs = np.empty((n_components, d, d), dtype=float)

    global_cov = np.cov(X, rowvar=False)
    global_cov = 0.5 * (global_cov + global_cov.T)
    global_cov += reg_covar * np.eye(d)

    for k in range(n_components):
        Xk = X[labels == k]
        nk = Xk.shape[0]

        weights[k] = nk / n_samples

        if nk == 0:
            means[k] = kmeans.cluster_centers_[k]
            cov = global_cov.copy()

        elif nk == 1:
            means[k] = Xk[0]
            cov = global_cov.copy()

        else:
            means[k] = np.mean(Xk, axis=0)
            cov = np.cov(Xk, rowvar=False)
            cov = 0.5 * (cov + cov.T)

            trace = np.trace(cov)
            eps = max(1e-10, 1e-8 * trace / max(1, d))
            cov += eps * np.eye(d)
            cov += reg_covar * np.eye(d)

        covs[k] = cov

    # In case empty clusters occurred, renormalize safely
    weights = weights / weights.sum()

    return weights, means, covs




def stabilize_input_gm(input_gm):
    if input_gm is None:
        return None

    pis, mus, Sigmas = input_gm

    # Force symmetry
    Sigmas = 0.5 * (Sigmas + np.swapaxes(Sigmas, -1, -2))

    # Add adaptive jitter
    d = Sigmas.shape[-1]
    traces = np.trace(Sigmas, axis1=-2, axis2=-1)
    eps = np.maximum(1e-10, 1e-8 * traces / d)
    Sigmas = Sigmas + eps[:, None, None] * np.eye(d)

    return pis, mus, Sigmas




import numpy as np

from utils.gm_utils import fit_gaussian_mixture_from_labels


def prepare_input_gm(data, soga_config, output_mode):
    """
    Fit and regularize the input Gaussian mixture.
    Returns
        (pis, mus, Sigmas), or None if the input GM is disabled.
    """

    if output_mode=='regression':

        gm = GaussianMixture(
            n_components=10, #hyperparm on the number of components to be fitted
            covariance_type="full",
            reg_covar=1e-6,
            random_state=0,
        )
        gm.fit(data["X_train"])

        pis = gm.weights_
        mus = gm.means_
        Sigmas = gm.covariances_
        
        return pis, mus, Sigmas

    gm_flag = soga_config.get("gm_n_components", None)

    if gm_flag is not True:
        print("Input GM disabled")
        return None

    pis, mus, Sigmas = fit_gaussian_mixture_from_labels(
        data["X_train"],
        data["y_train"],
    )

    print(
        f"Fitted input GM with per-label "
        f"({pis.shape[0]} components)"
    )

    # Enforce covariance symmetry.
    Sigmas = 0.5 * (
        Sigmas + np.swapaxes(Sigmas, -1, -2)
    )

    # Add a small diagonal regularization term.
    d = Sigmas.shape[-1]
    traces = np.trace(
        Sigmas,
        axis1=-2,
        axis2=-1,
    )

    eps = np.maximum(
        1e-10,
        1e-8 * traces / d,
    )

    Sigmas += eps[:, None, None] * np.eye(d)

    return pis, mus, Sigmas