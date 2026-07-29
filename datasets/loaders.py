from sklearn.datasets import (
    load_wine,
    load_breast_cancer,
    load_digits,
    load_iris,
    load_diabetes,
    fetch_california_housing,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
from torchvision import datasets
import os
from pathlib import Path
from scipy.special import logsumexp
import pandas as pd
from ucimlrepo import fetch_ucirepo


def _load_uci_regression_dataset(dataset):
    uci_ids = {
        "appliances_energy": 374,
        "appliances": 374,

        "energy_efficiency": 242,
        "energy": 242,

        "superconductivity": 464,
        "super": 464,

        "parkinsons_telemonitoring": 189,
        "parkinsons": 189,

        "aids": 890,
    }

    uci_data = fetch_ucirepo(id=uci_ids[dataset])

    X = uci_data.data.features.copy()
    y = uci_data.data.targets.copy()

    if dataset in ["appliances_energy", "appliances"]:
        X = X.drop(columns=["date"], errors="ignore")

    elif dataset in ["parkinsons_telemonitoring", "parkinsons"]:
        X = uci_data.data.features.copy()
        y = uci_data.data.targets.copy()

        # disease severity as scalar regression target.
        y = y[["total_UPDRS"]]

        X = X.drop(
            columns=[
                "motor_UPDRS",
                "total_UPDRS",
            ],
            errors="ignore",
        )

    X = pd.get_dummies(X, drop_first=False)

    X = X.to_numpy(dtype=np.float64)
    y = y.to_numpy(dtype=np.float64)

    if y.ndim == 1:
        y = y.reshape(-1, 1)

    return X, y


def _filter_ambiguous_samples(
    X,
    y,
    PCA_components=None,
    random_state=42,
    keep_quantile=0.8,
    threshold=None,
    reg=1e-6,
):
    """
    Filter samples whose posterior probability of the true label is too low,
    using one Gaussian per class with full covariance matrices.

    The filtering is done on the full dataset before train/test split.
    If PCA_components is not None, PCA is applied before filtering.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    # Standardize on the full dataset only for the cleaning step
    scaler_clean = StandardScaler()
    X_clean = scaler_clean.fit_transform(X)

    pca_clean = None
    if PCA_components is not None:
        pca_clean = PCA(n_components=PCA_components, random_state=random_state)
        X_clean = pca_clean.fit_transform(X_clean)

    classes = np.unique(y)
    K = len(classes)
    n, d = X_clean.shape

    log_joint = np.empty((n, K), dtype=np.float64)
    priors = np.array([(y == c).mean() for c in classes], dtype=np.float64)

    for j, c in enumerate(classes):
        Xc = X_clean[y == c]
        mu = Xc.mean(axis=0)

        # Full covariance with ridge regularization
        if Xc.shape[0] <= 1:
            cov = np.eye(d, dtype=np.float64)
        else:
            cov = np.cov(Xc, rowvar=False, bias=False)
            cov = np.atleast_2d(cov)
            cov = cov + reg * np.eye(d, dtype=np.float64)

        # Cholesky-based log-pdf for numerical stability
        L = np.linalg.cholesky(cov)
        diff = (X_clean - mu).T  # shape: (d, n)

        sol = np.linalg.solve(L, diff)
        quad = np.sum(sol * sol, axis=0)

        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        log_norm = -0.5 * (d * np.log(2.0 * np.pi) + logdet)

        log_joint[:, j] = np.log(priors[j] + 1e-12) + log_norm - 0.5 * quad

    log_post = log_joint - logsumexp(log_joint, axis=1, keepdims=True)
    true_class_idx = np.searchsorted(classes, y)
    true_post = np.exp(log_post[np.arange(n), true_class_idx])

    if threshold is not None:
        keep_mask = true_post >= threshold
    else:
        q = 1.0 - keep_quantile
        keep_threshold = np.quantile(true_post, q)
        keep_mask = true_post >= keep_threshold

    return keep_mask, true_post, scaler_clean, pca_clean


def load_dataset(dataset, test_size=0.5, random_state=42, PCA_components=None,
                 binary_labels=False, remove_ambiguous=False,
                 keep_quantile=0.5, ambiguous_threshold=None):
    """
    Load dataset and apply standard preprocessing.

    Classification datasets:
        wine, breast_cancer, digits, iris, mnist, fmnist

    Regression datasets:
        diabetes, california_housing

    For regression, y_train/y_test are returned with shape:
        (n_samples, n_outputs)
    """

    # classification_datasets = {"wine", "breast_cancer", "digits", "iris", "mnist", "fmnist"}
    # regression_datasets = {"diabetes", "california_housing"}

    # ============================================================
    # MNIST / Fashion-MNIST classification
    # ============================================================
    if dataset in ["mnist", "fmnist"]:
        env_var = "MNIST_DATA_DIR" if dataset == "mnist" else "FMNIST_DATA_DIR"
        folder_name = "mnist" if dataset == "mnist" else "fashion_mnist"

        data_root = os.environ.get(env_var)
        if data_root is None:
            data_root = Path(__file__).resolve().parents[1] / "data" / folder_name
        else:
            data_root = Path(data_root)
        data_root.mkdir(parents=True, exist_ok=True)

        dataset_cls = datasets.MNIST if dataset == "mnist" else datasets.FashionMNIST

        train_data = dataset_cls(root=str(data_root), train=True, download=True)
        test_data = dataset_cls(root=str(data_root), train=False, download=True)

        X_train = np.array(train_data.data).reshape(len(train_data), -1).astype(np.float32) / 255.0
        y_train = np.array(train_data.targets)

        X_test = np.array(test_data.data).reshape(len(test_data), -1).astype(np.float32) / 255.0
        y_test = np.array(test_data.targets)

        if binary_labels:
            classes = np.unique(y_train)[:2]

            mask_train = np.isin(y_train, classes)
            mask_test = np.isin(y_test, classes)

            X_train, y_train = X_train[mask_train], y_train[mask_train]
            X_test, y_test = X_test[mask_test], y_test[mask_test]

            y_train = (y_train == classes[1]).astype(int)
            y_test = (y_test == classes[1]).astype(int)

        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)
        n_train = len(X_train)

        if remove_ambiguous:
            keep_mask, _, _, _ = _filter_ambiguous_samples(
                X,
                y,
                PCA_components=PCA_components,
                random_state=random_state,
                keep_quantile=keep_quantile,
                threshold=ambiguous_threshold,
            )

            keep_mask_train = keep_mask[:n_train]
            keep_mask_test = keep_mask[n_train:]

            X_train = X_train[keep_mask_train]
            y_train = y_train[keep_mask_train]
            X_test = X_test[keep_mask_test]
            y_test = y_test[keep_mask_test]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        pca = None
        if PCA_components is not None:
            pca = PCA(n_components=PCA_components, random_state=random_state)
            X_train = pca.fit_transform(X_train)
            X_test = pca.transform(X_test)

        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "input_dim": X_train.shape[1],
            "output_dim": len(np.unique(y_train)),
            "scaler": scaler,
            "pca": pca,
            "task": "classification",
        }

    # ============================================================
    # Sklearn classification datasets
    # ============================================================
    if dataset == "wine":
        data = load_wine()
        task = "classification"
    elif dataset == "breast_cancer":
        data = load_breast_cancer()
        task = "classification"
    elif dataset == "digits":
        data = load_digits()
        task = "classification"
    elif dataset == "iris":
        data = load_iris()
        task = "classification"

    # ============================================================
    # Sklearn regression datasets
    # ============================================================
    elif dataset == "diabetes":
        data = load_diabetes()
        task = "regression"

    elif dataset == "california_housing" or dataset == "california":
        data = fetch_california_housing()
        task = "regression"

    elif dataset in [
        "appliances_energy",
        "appliances",
        "energy_efficiency",
        "energy",
        "superconductivity",
        "super",
        "parkinsons_telemonitoring",
        "parkinsons",
        "aids",
    ]:
        X, y = _load_uci_regression_dataset(dataset)
        data = None
        task = "regression"
    else:
        raise ValueError(
            f"Unsupported dataset: {dataset}. Supported datasets are: "
            "'wine', 'breast_cancer', 'digits', 'iris', 'mnist', 'fmnist', "
            "'diabetes', 'california_housing', 'appliances_energy', 'energy_efficiency', 'superconductivity', 'parkinsons_telemonitoring', 'parkinsons'."
        )
    if data is not None: #already loaded X and y for UCI regression datasets
        X = data.data
        y = data.target

    # ============================================================
    # Classification-specific preprocessing
    # ============================================================
    if task == "classification":
        if binary_labels:
            classes = np.unique(y)[:2]
            mask = np.isin(y, classes)
            X = X[mask]
            y = y[mask]
            y = (y == classes[1]).astype(int)

        if remove_ambiguous:
            keep_mask, _, _, _ = _filter_ambiguous_samples(
                X,
                y,
                PCA_components=PCA_components,
                random_state=random_state,
                keep_quantile=keep_quantile,
                threshold=ambiguous_threshold,
            )
            X = X[keep_mask]
            y = y[keep_mask]

        stratify = y

    # ============================================================
    # Regression-specific preprocessing
    # ============================================================
    else:
        if binary_labels:
            raise ValueError("binary_labels=True is only supported for classification datasets.")

        if remove_ambiguous:
            raise ValueError("remove_ambiguous=True is only supported for classification datasets.")

        y = np.asarray(y)

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        stratify = None

    # ============================================================
    # Train/test split
    # ============================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    # ============================================================
    # Scale inputs
    # ============================================================
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    # ============================================================
    # Scale outputs for regression
    # ============================================================
    if task == "regression":
        y_scaler = StandardScaler()
        y_train = y_scaler.fit_transform(y_train)
        y_test = y_scaler.transform(y_test)
    # ============================================================
    # Optional PCA
    # ============================================================
    pca = None
    if PCA_components is not None:
        pca = PCA(n_components=PCA_components, random_state=random_state)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    output_dim = len(np.unique(y_train)) if task == "classification" else y_train.shape[1]

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "input_dim": X_train.shape[1],
        "output_dim": output_dim,
        "scaler": scaler,
        "pca": pca,
        "task": task,
    }