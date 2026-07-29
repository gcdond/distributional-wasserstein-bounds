
"""
This is used for generating some plots in the supplementary material, regarding some pairwise diagnostics of the SOGA and MC methods.
Can SOGA detect differences in behavior between two models that have similar accuracy? If so, can it also detect local internal differences?
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.special import logsumexp
import sys
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
PROJECT_ROOT = Path(__file__).resolve().parents[1]
from scipy.spatial import cKDTree
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from experiments.pairwise_surrogate import (
    joint_gm_from_two_sklearn_relu_mlps,
)
from utils.mlp_forward import mlp_logits
from utils.mlp_params import get_input_output_dim_from_mlp

PAPER_STYLE = {
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "savefig.dpi": 300,
}


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------


def _as_2d(values: Any) -> np.ndarray:
    """Return an array with shape (n_samples, n_outputs)."""
    array = np.asarray(values)

    if array.ndim == 1:
        array = array[:, None]

    if array.ndim != 2:
        raise ValueError(
            f"Expected a one- or two-dimensional array, got {array.shape}."
        )

    return array


def _get_model(population_item: Any) -> Any:
    """Extract the sklearn model from a population entry."""
    if isinstance(population_item, Mapping):
        return population_item["mlp"]

    return population_item


def _normalise_labels(y: Any) -> np.ndarray:
    """Convert one-hot labels to class indices when necessary."""
    labels = np.asarray(y)

    if labels.ndim == 2 and labels.shape[1] > 1:
        return np.argmax(labels, axis=1)

    return labels.reshape(-1)


def _labels_from_logits(model: Any, logits: Any) -> np.ndarray:
    """Convert raw model outputs into predicted class labels."""
    logits = _as_2d(logits)
    classes = np.asarray(getattr(model, "classes_", []))

    # Binary sklearn MLPs may expose a single logit.
    if logits.shape[1] == 1:
        encoded = (logits[:, 0] >= 0.0).astype(int)

        if classes.size == 2:
            return classes[encoded]

        return encoded

    encoded = np.argmax(logits, axis=1)

    if classes.size == logits.shape[1]:
        return classes[encoded]

    return encoded


def _encode_labels(values: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Map arbitrary class labels to 0, ..., C-1."""
    mapping = {
        class_value: class_index
        for class_index, class_value in enumerate(classes.tolist())
    }

    return np.asarray(
        [mapping[value] for value in np.asarray(values).reshape(-1)],
        dtype=int,
    )


def _feature_names(
    data: Mapping[str, Any],
    feature_indices: tuple[int, int],
) -> tuple[str, str]:
    names = data.get("feature_names")

    if names is not None and len(names) > max(feature_indices):
        return (
            str(names[feature_indices[0]]),
            str(names[feature_indices[1]]),
        )

    return (
        f"Feature {feature_indices[0] + 1}",
        f"Feature {feature_indices[1] + 1}",
    )


def _save_png(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Pair metadata and pair selection
# ---------------------------------------------------------------------------


def _attach_pair_indices(
    results: pd.DataFrame,
    population_size: int,
) -> pd.DataFrame:
    """Add internal _model_i and _model_j columns."""
    frame = results.copy()

    possible_columns = (
        ("model_i", "model_j"),
        ("model_1", "model_2"),
        ("i", "j"),
    )

    for left_column, right_column in possible_columns:
        if left_column in frame.columns and right_column in frame.columns:
            frame["_model_i"] = frame[left_column].astype(int)
            frame["_model_j"] = frame[right_column].astype(int)
            return frame

    # This is safe only if every pair is present in combinations order.
    expected_pairs = list(combinations(range(population_size), 2))

    if len(frame) == len(expected_pairs):
        frame["_model_i"] = [pair[0] for pair in expected_pairs]
        frame["_model_j"] = [pair[1] for pair in expected_pairs]
        return frame

    raise ValueError(
        "Pair identifiers were not found in results. Add model_i and model_j "
        "to the rows returned by run_surrogate_joint_gm_vs_rmse."
    )


def _prepare_pair_results(
    results: pd.DataFrame,
    population: Sequence[Any],
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Add test accuracies and absolute accuracy differences."""
    frame = _attach_pair_indices(results, len(population))

    accuracies = np.asarray(
        [
            np.mean(
                np.asarray(_get_model(item).predict(x_test)).reshape(-1)
                == y_test
            )
            for item in population
        ],
        dtype=float,
    )

    model_i = frame["_model_i"].to_numpy(dtype=int)
    model_j = frame["_model_j"].to_numpy(dtype=int)

    frame["accuracy_i"] = accuracies[model_i]
    frame["accuracy_j"] = accuracies[model_j]
    frame["accuracy_diff"] = np.abs(
        frame["accuracy_i"] - frame["accuracy_j"]
    )

    return frame, accuracies


def _select_pairs(
    results: pd.DataFrame,
    *,
    max_accuracy_diff: float,
    selection_metric: str,
    top_k: int,
) -> tuple[pd.DataFrame, float]:
    """Select similar-accuracy pairs with the largest behavioral discrepancy."""
    if selection_metric not in results.columns:
        raise KeyError(
            f"Column {selection_metric!r} was not found in results."
        )

    finite = results[
        np.isfinite(results["accuracy_diff"])
        & np.isfinite(results[selection_metric])
    ].copy()

    if finite.empty:
        raise ValueError("No finite pairwise observations were found.")

    threshold = float(max_accuracy_diff)
    candidates = finite[finite["accuracy_diff"] <= threshold]

    # Fallback when the requested threshold selects no models.
    if candidates.empty:
        threshold = float(finite["accuracy_diff"].quantile(0.20))
        candidates = finite[finite["accuracy_diff"] <= threshold]

    selected = candidates.nlargest(
        max(1, int(top_k)),
        selection_metric,
    ).copy()

    return selected, threshold


# ---------------------------------------------------------------------------
# Population-level figures
# ---------------------------------------------------------------------------


def _plot_accuracy_vs_soga(
    results: pd.DataFrame,
    selected: pd.DataFrame,
    wasserstein_column: str,
    output_path: Path,
) -> Path:
    """Plot aggregate performance difference against SOGA discrepancy."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 2.65))

        ax.scatter(
            results["accuracy_diff"],
            results[wasserstein_column],
            s=15,
            color="0.45",
            alpha=0.60,
            edgecolors="none",
            rasterized=True,
        )

        for _, row in selected.iterrows():
            ax.scatter(
                row["accuracy_diff"],
                row[wasserstein_column],
                marker="*",
                s=85,
                color="black",
                zorder=5,
            )

        ax.set_xlabel(
            r"Absolute test accuracy difference $|\Delta\mathrm{Acc}|$"
        )
        ax.set_ylabel(r"Wasserstein distance $MW_2$")
        ax.grid(alpha=0.18, linewidth=0.5)

        fig.tight_layout()
        return _save_png(fig, output_path)



def _plot_accuracy_vs_soga_without_marker(
    results: pd.DataFrame,
    selected: pd.DataFrame,
    wasserstein_column: str,
    output_path: Path,
) -> Path:
    """Plot aggregate performance difference against SOGA discrepancy."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 2.65))

        ax.scatter(
            results["accuracy_diff"],
            results[wasserstein_column],
            s=15,
            color="0.45",
            alpha=0.60,
            edgecolors="none",
            rasterized=True,
        )

        ax.set_xlabel(
            r"Absolute test accuracy difference $|\Delta\mathrm{Acc}|$"
        )
        ax.set_ylabel(r"Wasserstein distance $MW_2$")
        ax.grid(alpha=0.18, linewidth=0.5)

        fig.tight_layout()
        return _save_png(fig, output_path)

    
def _plot_mc_vs_wasserstein(
    results: pd.DataFrame,
    selected: pd.DataFrame,
    mc_column: str,
    wasserstein_column: str,
    output_path: Path,
) -> Path:
    """Plot MC logit discrepancy against the Wasserstein distance."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 2.65))

        x = results[mc_column].to_numpy(dtype=float)
        y = results[wasserstein_column].to_numpy(dtype=float)

        ax.scatter(
            x,
            y,
            s=15,
            color="0.45",
            alpha=0.60,
            edgecolors="none",
            rasterized=True,
        )

        finite = np.isfinite(x) & np.isfinite(y)

        if np.any(finite):
            lower = min(np.min(x[finite]), np.min(y[finite]))
            upper = max(np.max(x[finite]), np.max(y[finite]))
            padding = 0.03 * max(upper - lower, 1e-12)

            ax.plot(
                [lower - padding, upper + padding],
                [lower - padding, upper + padding],
                linestyle=":",
                color="0.2",
                linewidth=1.0,
            )

        for case_number, (_, row) in enumerate(
            selected.iterrows(),
            start=1,
        ):
            ax.scatter(
                row[mc_column],
                row[wasserstein_column],
                marker="*",
                s=85,
                color="black",
                zorder=5,
            )


        ax.set_xlabel("MC logit RMS discrepancy")
        ax.set_ylabel(r"Wasserstein distance $MW_2$")
        ax.grid(alpha=0.18, linewidth=0.5)

        # Intentionally no legend.
        fig.tight_layout()
        return _save_png(fig, output_path)

def _plot_mc_vs_wasserstein_without_marker(
    results: pd.DataFrame,
    selected: pd.DataFrame,
    mc_column: str,
    wasserstein_column: str,
    output_path: Path,
) -> Path:
    """Plot MC logit discrepancy against the Wasserstein distance."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 2.65))

        x = results[mc_column].to_numpy(dtype=float)
        y = results[wasserstein_column].to_numpy(dtype=float)

        ax.scatter(
            x,
            y,
            s=15,
            color="0.45",
            alpha=0.60,
            edgecolors="none",
            rasterized=True,
        )

        finite = np.isfinite(x) & np.isfinite(y)

        if np.any(finite):
            lower = min(np.min(x[finite]), np.min(y[finite]))
            upper = max(np.max(x[finite]), np.max(y[finite]))
            padding = 0.03 * max(upper - lower, 1e-12)

            ax.plot(
                [lower - padding, upper + padding],
                [lower - padding, upper + padding],
                linestyle=":",
                color="0.2",
                linewidth=1.0,
            )


        ax.set_xlabel("MC logit RMS discrepancy")
        ax.set_ylabel(r"Wasserstein distance $MW_2$")
        ax.grid(alpha=0.18, linewidth=0.5)

        # Intentionally no legend.
        fig.tight_layout()
        return _save_png(fig, output_path)

# ---------------------------------------------------------------------------
# Two-dimensional input slice
# ---------------------------------------------------------------------------


def _build_slice_grid(
    x: np.ndarray,
    feature_indices: tuple[int, int],
    *,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a two-dimensional slice through the input space.

    The two selected features vary over the grid. Every other feature is fixed
    to its median value in the test set.
    """
    first_feature, second_feature = feature_indices

    x_limits = np.quantile(
        x[:, first_feature],
        [0.01, 0.99],
    )
    y_limits = np.quantile(
        x[:, second_feature],
        [0.01, 0.99],
    )

    x_margin = 0.08 * max(x_limits[1] - x_limits[0], 1e-8)
    y_margin = 0.08 * max(y_limits[1] - y_limits[0], 1e-8)

    x_axis = np.linspace(
        x_limits[0] - x_margin,
        x_limits[1] + x_margin,
        grid_size,
    )
    y_axis = np.linspace(
        y_limits[0] - y_margin,
        y_limits[1] + y_margin,
        grid_size,
    )

    xx, yy = np.meshgrid(x_axis, y_axis)

    reference_input = np.median(x, axis=0)
    grid = np.repeat(reference_input[None, :], xx.size, axis=0)

    grid[:, first_feature] = xx.ravel()
    grid[:, second_feature] = yy.ravel()

    return xx, yy, grid


def _valid_contour_levels(
    prediction_grid: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Return only class-boundary levels present in a prediction grid."""
    levels = np.arange(n_classes - 1, dtype=float) + 0.5

    minimum = np.min(prediction_grid)
    maximum = np.max(prediction_grid)

    return levels[(levels > minimum) & (levels < maximum)]


def _plot_decision_boundaries(
    *,
    xx: np.ndarray,
    yy: np.ndarray,
    predictions_i: np.ndarray,
    predictions_j: np.ndarray,
    x_test: np.ndarray,
    y_encoded: np.ndarray,
    feature_indices: tuple[int, int],
    feature_names: tuple[str, str],
    model_i_index: int,
    model_j_index: int,
    show_points: bool,
    max_points: int,
    random_seed: int,
    output_path: Path,
) -> Path:
    """Plot exact decision boundaries and their disagreement region."""
    n_classes = int(
        max(
            np.max(predictions_i),
            np.max(predictions_j),
            np.max(y_encoded),
        )
        + 1
    )

    disagreement = predictions_i != predictions_j

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 3.0))

        if np.any(disagreement):
            ax.contourf(
                xx,
                yy,
                disagreement.astype(float),
                levels=[0.5, 1.5],
                colors=["0.82"],
                alpha=0.65,
            )

        levels_i = _valid_contour_levels(
            predictions_i,
            n_classes,
        )
        levels_j = _valid_contour_levels(
            predictions_j,
            n_classes,
        )

        if len(levels_i):
            ax.contour(
                xx,
                yy,
                predictions_i,
                levels=levels_i,
                colors="black",
                linestyles="solid",
                linewidths=1.25,
            )

        if len(levels_j):
            ax.contour(
                xx,
                yy,
                predictions_j,
                levels=levels_j,
                colors="black",
                linestyles="dashed",
                linewidths=1.25,
            )

        if show_points:
            rng = np.random.default_rng(random_seed)

            if len(x_test) > max_points:
                indices = rng.choice(
                    len(x_test),
                    size=max_points,
                    replace=False,
                )
            else:
                indices = np.arange(len(x_test))

            cmap = ListedColormap(
                plt.get_cmap("tab10").colors[:n_classes]
            )

            ax.scatter(
                x_test[indices, feature_indices[0]],
                x_test[indices, feature_indices[1]],
                c=y_encoded[indices],
                cmap=cmap,
                s=11,
                alpha=0.75,
                edgecolors="white",
                linewidths=0.2,
                rasterized=True,
            )

        legend_handles = [
            Line2D(
                [0],
                [0],
                color="black",
                linestyle="solid",
                label=f"Model {model_i_index}",
            ),
            Line2D(
                [0],
                [0],
                color="black",
                linestyle="dashed",
                label=f"Model {model_j_index}",
            ),
            Patch(
                facecolor="0.82",
                edgecolor="none",
                label="Disagreement",
            ),
        ]

        ax.legend(
            handles=legend_handles,
            frameon=False,
            loc="best",
        )

        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])

        fig.tight_layout()
        return _save_png(fig, output_path)


def _plot_discrepancy_heatmap(
    *,
    xx: np.ndarray,
    yy: np.ndarray,
    discrepancy: np.ndarray,
    feature_names: tuple[str, str],
    maximum: float,
    output_path: Path,
) -> Path:
    """Plot one discrepancy heatmap."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 3.0))

        image = ax.pcolormesh(
            xx,
            yy,
            discrepancy,
            shading="auto",
            vmin=0.0,
            vmax=maximum,
            rasterized=True,
        )

        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])

        colorbar = fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.035,
        )
        colorbar.set_label(r"$\|f_i(x)-f_j(x)\|_2$")

        fig.tight_layout()
        return _save_png(fig, output_path)


# ---------------------------------------------------------------------------
# Conditional SOGA logits
# ---------------------------------------------------------------------------


def _conditional_soga_logits(
    pis: np.ndarray,
    mus: np.ndarray,
    sigmas: np.ndarray,
    x_values: np.ndarray,
    *,
    input_dim: int,
    output_dim: int,
    covariance_floor: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute conditional mean logits E[Y_i|X=x] and E[Y_j|X=x].
    Joint state:
        [X, logits_i, logits_j]
    """
    pis = np.asarray(pis, dtype=float).reshape(-1)
    mus = np.asarray(mus, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    x_values = _as_2d(x_values)

    expected_dimension = input_dim + 2 * output_dim

    if mus.shape[1] != expected_dimension:
        raise ValueError(
            "The joint SOGA state must contain only "
            "[X, logits_i, logits_j]. "
            f"Expected dimension {expected_dimension}, got {mus.shape[1]}."
        )

    pis = np.clip(pis, np.finfo(float).tiny, None)
    pis /= np.sum(pis)

    output_slice = slice(
        input_dim,
        input_dim + 2 * output_dim,
    )

    component_parameters = []

    for component in range(len(pis)):
        mean_x = mus[component, :input_dim]
        mean_y = mus[component, output_slice]

        # Symmetrize the full joint covariance of this component.
        component_covariance = np.asarray(
            sigmas[component],
            dtype=float,
        )

        component_covariance = 0.5 * (
            component_covariance + component_covariance.T
        )

        if not np.all(np.isfinite(component_covariance)):
            raise ValueError(
                f"Component {component}: covariance contains NaN or Inf."
            )

        # Project the complete joint covariance onto the positive-definite cone.
        eigenvalues, eigenvectors = np.linalg.eigh(
            component_covariance
        )

        spectral_scale = max(
            float(np.max(np.abs(eigenvalues))),
            1.0,
        )

        minimum_eigenvalue = covariance_floor * spectral_scale

        if eigenvalues[0] < -1e-6 * spectral_scale:
            print(
                f"Warning: component {component} has a negative covariance "
                f"eigenvalue: {eigenvalues[0]:.3e}"
            )

        regularized_eigenvalues = np.maximum(
            eigenvalues,
            minimum_eigenvalue,
        )

        component_covariance = (
            eigenvectors
            * regularized_eigenvalues
        ) @ eigenvectors.T

        # Extract the input and output-input blocks after
        # regularizing the complete joint covariance.
        covariance_xx = sigmas[
            component,
            :input_dim,
            :input_dim,
        ].copy()

        covariance_yx = sigmas[
            component,
            output_slice,
            :input_dim,
        ].copy()

        covariance_xx = 0.5 * (
            covariance_xx + covariance_xx.T
        )

        #regularize if needed
        try:
            cholesky_xx = np.linalg.cholesky(covariance_xx)
            print('no regularization needed...')
            

        except np.linalg.LinAlgError:
            print("regularizing...")
            eigenvalues = np.linalg.eigvalsh(covariance_xx)

            scale = max(
                float(np.max(np.abs(eigenvalues))),
                1.0,
            )

            shift = max(
                0.0,
                -float(eigenvalues[0])
                + covariance_floor * scale,
            )

            covariance_xx += shift * np.eye(input_dim)

            cholesky_xx = np.linalg.cholesky(covariance_xx)

        precision = np.linalg.solve(
            covariance_xx,
            np.eye(input_dim),
        )

        log_determinant = 2.0 * np.sum(
            np.log(np.diag(cholesky_xx))
        )

        conditional_gain = covariance_yx @ precision
        component_parameters.append(
            (
                mean_x,
                mean_y,
                precision,
                log_determinant,
                conditional_gain,
            )
        )

    conditional_i = np.empty(
        (len(x_values), output_dim),
        dtype=float,
    )
    conditional_j = np.empty(
        (len(x_values), output_dim),
        dtype=float,
    )

    gaussian_constant = input_dim * np.log(2.0 * np.pi)

    for start in range(0, len(x_values), batch_size):
        stop = min(start + batch_size, len(x_values))
        batch = x_values[start:stop]

        log_weights = np.empty(
            (len(batch), len(pis)),
            dtype=float,
        )
        conditional_component_means = np.empty(
            (len(batch), len(pis), 2 * output_dim),
            dtype=float,
        )

        for component, parameters in enumerate(
            component_parameters
        ):
            (
                mean_x,
                mean_y,
                precision,
                log_determinant,
                conditional_gain,
            ) = parameters

            difference = batch - mean_x

            quadratic_term = np.einsum(
                "bi,ij,bj->b",
                difference,
                precision,
                difference,
                optimize=True,
            )

            log_weights[:, component] = (
                np.log(pis[component])
                - 0.5
                * (
                    gaussian_constant
                    + log_determinant
                    + quadratic_term
                )
            )

            conditional_component_means[:, component, :] = (
                mean_y
                + difference @ conditional_gain.T
            )

        posterior_weights = np.exp(
            log_weights
            - logsumexp(
                log_weights,
                axis=1,
                keepdims=True,
            )
        )

        conditional_mean = np.einsum(
            "bk,bko->bo",
            posterior_weights,
            conditional_component_means,
            optimize=True,
        )

        conditional_i[start:stop] = conditional_mean[
            :,
            :output_dim,
        ]
        conditional_j[start:stop] = conditional_mean[
            :,
            output_dim:,
        ]

    return conditional_i, conditional_j


def _compute_joint_soga(
    model_i: Any,
    model_j: Any,
    input_gm: Any,
    soga_config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute the joint SOGA mixture for one selected pair."""
    result = joint_gm_from_two_sklearn_relu_mlps(
        model_i,
        model_j,
        n_components=int(soga_config["n_pruned_soga"]),
        input_gm=input_gm,
        error_tolerance=float(
            soga_config.get("error_tolerance", 1e-4)
        ),
        cov_threshold=soga_config.get("cov_threshold"),
        drop_hidden_after_logits=True,
        return_metadata=False,
    )

    return (
        np.asarray(result[0]),
        np.asarray(result[1]),
        np.asarray(result[2]),
    )


# ---------------------------------------------------------------------------
# Pair metrics
# ---------------------------------------------------------------------------


def _plot_metrics_table(
    row: pd.Series,
    *,
    mc_column: str,
    wasserstein_column: str,
    output_path: Path,
) -> Path:
    """Save a compact summary of the three evaluation layers.

    The only SOGA distributional metric shown is the Wasserstein distance.
    """
    model_i = int(row["_model_i"])
    model_j = int(row["_model_j"])

    table_rows = [
        (
            f"Accuracy model {model_i}",
            f"{row['accuracy_i']:.4f}",
        ),
        (
            f"Accuracy model {model_j}",
            f"{row['accuracy_j']:.4f}",
        ),
        (
            r"$|\Delta\mathrm{Accuracy}|$",
            f"{row['accuracy_diff']:.4f}",
        ),
        (
            "MC logit RMS",
            f"{row[mc_column]:.4f}",
        ),
        (
            r"SOGA $MW_2$",
            f"{row[wasserstein_column]:.4f}",
        ),
    ]

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 1.65))
        ax.axis("off")

        table = ax.table(
            cellText=table_rows,
            colLabels=["Metric", "Value"],
            cellLoc="left",
            colLoc="left",
            loc="center",
            colWidths=[0.72, 0.28],
        )

        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1.0, 1.22)

        for (row_index, column_index), cell in table.get_celld().items():
            cell.set_linewidth(0.5)
            cell.set_edgecolor("0.75")

            if row_index == 0:
                cell.set_text_props(weight="bold")
                cell.set_facecolor("0.92")
            else:
                cell.set_facecolor("white")

        fig.tight_layout(pad=0.1)
        return _save_png(fig, output_path)


# ---------------------------------------------------------------------------
# Representative pair
# ---------------------------------------------------------------------------


def _create_pair_figures(
    *,
    row: pd.Series,
    case_number: int,
    population: Sequence[Any],
    data: Mapping[str, Any],
    input_gm: Any,
    config: Mapping[str, Any],
    diagnostics_dir: Path,
    mc_column: str,
    wasserstein_column: str,
) -> dict[str, Path]:
    model_i_index = int(row["_model_i"])
    model_j_index = int(row["_model_j"])

    model_i = _get_model(population[model_i_index])
    model_j = _get_model(population[model_j_index])

    x_test = _as_2d(data["X_test"])
    y_test = _normalise_labels(data["y_test"])

    input_dim_i, output_dim_i = get_input_output_dim_from_mlp(
        model_i
    )
    input_dim_j, output_dim_j = get_input_output_dim_from_mlp(
        model_j
    )

    if (
        input_dim_i != input_dim_j
        or output_dim_i != output_dim_j
    ):
        raise ValueError(
            "The selected models must have the same architecture."
        )
    dataset_config = config.get("dataset", {})

    if isinstance(dataset_config, Mapping):
        dataset_name = str(
            dataset_config.get(
                "dataset",
                dataset_config.get("name", ""),
            )
        ).lower()
    else:
        dataset_name = str(dataset_config).lower()

    if "mnist" in dataset_name and input_dim_i == 784:
        return _create_mnist_sample_figures(
            row=row,
            case_number=case_number,
            model_i=model_i,
            model_j=model_j,
            model_i_index=model_i_index,
            model_j_index=model_j_index,
            data=data,
            input_gm=input_gm,
            config=config,
            diagnostics_dir=diagnostics_dir,
            mc_column=mc_column,
            wasserstein_column=wasserstein_column,
            input_dim=input_dim_i,
            output_dim=output_dim_i,
        )

    diagnostic_config = config.get("pair_diagnostics", {})

    feature_indices = tuple(
        diagnostic_config.get("feature_indices", (0, 1))
    )

    if len(feature_indices) != 2:
        raise ValueError(
            "feature_indices must contain exactly two values."
        )

    feature_indices = (
        int(feature_indices[0]),
        int(feature_indices[1]),
    )

    if max(feature_indices) >= input_dim_i:
        raise IndexError(
            f"Feature indices {feature_indices} are invalid for "
            f"input dimension {input_dim_i}."
        )

    grid_size = int(
        diagnostic_config.get("grid_size", 160)
    )

    xx, yy, grid = _build_slice_grid(
        x_test,
        feature_indices,
        grid_size=grid_size,
    )

    feature_names = _feature_names(
        data,
        feature_indices,
    )

    # Exact model evaluations on the two-dimensional slice.
    direct_logits_i = _as_2d(
        mlp_logits(model_i, grid)
    )
    direct_logits_j = _as_2d(
        mlp_logits(model_j, grid)
    )

    direct_labels_i = _labels_from_logits(
        model_i,
        direct_logits_i,
    )
    direct_labels_j = _labels_from_logits(
        model_j,
        direct_logits_j,
    )

    classes = np.unique(
        np.concatenate(
            [
                y_test,
                direct_labels_i,
                direct_labels_j,
            ]
        )
    )

    direct_encoded_i = _encode_labels(
        direct_labels_i,
        classes,
    ).reshape(xx.shape)

    direct_encoded_j = _encode_labels(
        direct_labels_j,
        classes,
    ).reshape(xx.shape)

    y_encoded = _encode_labels(
        y_test,
        classes,
    )

    direct_discrepancy = np.linalg.norm(
        direct_logits_i - direct_logits_j,
        axis=1,
    ).reshape(xx.shape)

    # Joint SOGA reconstruction for the selected pair.
    pis, mus, sigmas = _compute_joint_soga(
        model_i,
        model_j,
        input_gm,
        config["soga"],
    )

    soga_logits_i, soga_logits_j = _conditional_soga_logits(
        pis,
        mus,
        sigmas,
        grid,
        input_dim=input_dim_i,
        output_dim=output_dim_i,
        covariance_floor=float(
            diagnostic_config.get(
                "covariance_floor",
                1e-8,
            )
        ),
        batch_size=int(
            diagnostic_config.get(
                "conditional_batch_size",
                2048,
            )
        ),
    )

    soga_discrepancy = np.linalg.norm(
        soga_logits_i - soga_logits_j,
        axis=1,
    ).reshape(xx.shape)

    # Use an identical color scale for direct and SOGA maps.
    shared_maximum = max(
        float(np.max(direct_discrepancy)),
        float(np.max(soga_discrepancy)),
        np.finfo(float).eps,
    )
    map_diagnostics = compute_discrepancy_map_diagnostics(
        direct_discrepancy,
        soga_discrepancy,
        hotspot_fraction=float(
            diagnostic_config.get("hotspot_fraction", 0.20)
        ),
    )

    map_diagnostics.update(
        {
            "case": case_number,
            "model_i": model_i_index,
            "model_j": model_j_index,
            "accuracy_i": float(row["accuracy_i"]),
            "accuracy_j": float(row["accuracy_j"]),
            "accuracy_diff": float(row["accuracy_diff"]),
            "mc_logit_rms": float(row[mc_column]),
            "soga_wasserstein": float(row[wasserstein_column]),
            "feature_i": feature_indices[0],
            "feature_j": feature_indices[1],
            "grid_size": grid_size,
        }
    )

    # Projected points are misleading for high-dimensional slices.
    show_projected_points = bool(
        diagnostic_config.get(
            "show_projected_points",
            False,
        )
    )

    show_points = (
        input_dim_i == 2
        or show_projected_points
    )

    if input_dim_i > 2 and not show_points:
        print(
            f"Case {case_number}: test points are not shown because "
            "the boundaries use a median-valued slice of the remaining "
            f"{input_dim_i - 2} features."
        )

    prefix = diagnostics_dir / f"case_{case_number:02d}"

    paths = {}

    paths["boundaries"] = _plot_decision_boundaries(
        xx=xx,
        yy=yy,
        predictions_i=direct_encoded_i,
        predictions_j=direct_encoded_j,
        x_test=x_test,
        y_encoded=y_encoded,
        feature_indices=feature_indices,
        feature_names=feature_names,
        model_i_index=model_i_index,
        model_j_index=model_j_index,
        show_points=show_points,
        max_points=int(
            diagnostic_config.get("max_points", 1200)
        ),
        random_seed=int(
            diagnostic_config.get("random_seed", 0)
        )
        + case_number,
        output_path=Path(
            f"{prefix}_boundaries.png"
        ),
    )

    paths["direct_discrepancy"] = _plot_discrepancy_heatmap(
        xx=xx,
        yy=yy,
        discrepancy=direct_discrepancy,
        feature_names=feature_names,
        maximum=shared_maximum,
        output_path=Path(
            f"{prefix}_direct_logit_discrepancy.png"
        ),
    )

    paths["soga_discrepancy"] = _plot_discrepancy_heatmap(
        xx=xx,
        yy=yy,
        discrepancy=soga_discrepancy,
        feature_names=feature_names,
        maximum=shared_maximum,
        output_path=Path(
            f"{prefix}_soga_logit_discrepancy.png"
        ),
    )

    paths["metrics"] = _plot_metrics_table(
        row,
        mc_column=mc_column,
        wasserstein_column=wasserstein_column,
        output_path=Path(
            f"{prefix}_metrics.png"
        ),
    )

    return paths, map_diagnostics

def compute_discrepancy_map_diagnostics(
    direct_discrepancy: np.ndarray,
    soga_discrepancy: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    hotspot_fraction: float = 0.20,
) -> dict[str, float]:
    """Compare direct and SOGA pointwise discrepancy maps.

    Parameters
    ----------
    direct_discrepancy
        Reference map obtained by evaluating the actual neural networks.
    soga_discrepancy
        Map obtained from SOGA conditional mean logits.
    weights
        Optional probability weights for the grid points. If omitted, all
        grid points receive equal weight.
    hotspot_fraction
        Fraction of highest-discrepancy points used for hotspot IoU.

    Returns
    -------
    dict
        Pearson and Spearman correlations, weighted errors, scale ratio,
        calibration coefficients, and hotspot overlap.
    """
    direct = np.asarray(direct_discrepancy, dtype=float).ravel()
    soga = np.asarray(soga_discrepancy, dtype=float).ravel()

    if direct.shape != soga.shape:
        raise ValueError(
            "direct_discrepancy and soga_discrepancy must have the same shape."
        )

    finite = np.isfinite(direct) & np.isfinite(soga)

    if weights is not None:
        weights = np.asarray(weights, dtype=float).ravel()

        if weights.shape != direct.shape:
            raise ValueError("weights must have the same shape as the maps.")

        finite &= np.isfinite(weights) & (weights >= 0)

    direct = direct[finite]
    soga = soga[finite]

    if direct.size < 3:
        raise ValueError("At least three finite grid points are required.")

    if weights is None:
        weights = np.ones(direct.size, dtype=float)
    else:
        weights = weights[finite]

    if np.sum(weights) <= 0:
        raise ValueError("The sum of weights must be positive.")

    weights = weights / np.sum(weights)

    error = soga - direct

    weighted_mse = np.sum(weights * error**2)
    weighted_rmse = np.sqrt(weighted_mse)
    weighted_mae = np.sum(weights * np.abs(error))

    direct_rms = np.sqrt(np.sum(weights * direct**2))
    weighted_nrmse = (
        weighted_rmse / direct_rms
        if direct_rms > 0
        else np.nan
    )

    direct_mean = np.sum(weights * direct)
    soga_mean = np.sum(weights * soga)

    scale_ratio = (
        soga_mean / direct_mean
        if direct_mean > 0
        else np.nan
    )

    # Weighted least-squares calibration:
    # direct ≈ intercept + slope * soga
    design = np.column_stack(
        [np.ones_like(soga), soga]
    )
    weighted_design = design * np.sqrt(weights[:, None])
    weighted_target = direct * np.sqrt(weights)

    intercept, slope = np.linalg.lstsq(
        weighted_design,
        weighted_target,
        rcond=None,
    )[0]

    pearson = (
        pearsonr(direct, soga).statistic
        if np.std(direct) > 0 and np.std(soga) > 0
        else np.nan
    )

    spearman = (
        spearmanr(direct, soga).statistic
        if np.std(direct) > 0 and np.std(soga) > 0
        else np.nan
    )

    if not 0 < hotspot_fraction < 1:
        raise ValueError("hotspot_fraction must be between 0 and 1.")

    direct_threshold = np.quantile(
        direct,
        1.0 - hotspot_fraction,
    )
    soga_threshold = np.quantile(
        soga,
        1.0 - hotspot_fraction,
    )

    direct_hotspot = direct >= direct_threshold
    soga_hotspot = soga >= soga_threshold

    intersection = np.sum(direct_hotspot & soga_hotspot)
    union = np.sum(direct_hotspot | soga_hotspot)

    hotspot_iou = (
        intersection / union
        if union > 0
        else np.nan
    )

    return {
        "map_pearson": float(pearson),
        "map_spearman": float(spearman),
        "map_weighted_rmse": float(weighted_rmse),
        "map_weighted_nrmse": float(weighted_nrmse),
        "map_weighted_mae": float(weighted_mae),
        "map_direct_mean": float(direct_mean),
        "map_soga_mean": float(soga_mean),
        "map_scale_ratio": float(scale_ratio),
        "map_calibration_intercept": float(intercept),
        "map_calibration_slope": float(slope),
        "map_hotspot_fraction": float(hotspot_fraction),
        "map_hotspot_iou": float(hotspot_iou),
        "map_n_points": int(direct.size),
    }
def save_pair_map_diagnostics(
    diagnostics: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(diagnostics)
    dataframe.to_csv(output_path, index=False)

    return output_path
# ---------------------------------------------------------------------------
# Wrapping up
# ---------------------------------------------------------------------------


def create_logits_pair_diagnostics(
    results: pd.DataFrame,
    population: Sequence[Any],
    data: Mapping[str, Any],
    input_gm: Any,
    config: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Create all logits pair diagnostics with one call from main."""
    diagnostic_config = config.get("pair_diagnostics", {})

    if not diagnostic_config.get("enabled", True):
        return {"enabled": False}

    if config["soga"]["output_mode"] != "logits":
        return {
            "enabled": False,
            "reason": "Diagnostics are currently defined for logits only.",
        }

    if not isinstance(results, pd.DataFrame):
        results = pd.DataFrame(results)

    x_test = _as_2d(data["X_test"])
    y_test = _normalise_labels(data["y_test"])

    results, accuracies = _prepare_pair_results(
        results,
        population,
        x_test,
        y_test,
    )

    mc_column = str(
        diagnostic_config.get("mc_column", "rmse")
    )
    wasserstein_column = str(
        diagnostic_config.get(
            "wasserstein_column",
            "dist",
        )
    )

    for required_column in (
        mc_column,
        wasserstein_column,
    ):
        if required_column not in results.columns:
            raise KeyError(
                f"Required results column {required_column!r} "
                "was not found."
            )

    selected, used_threshold = _select_pairs(
        results,
        max_accuracy_diff=float(
            diagnostic_config.get(
                "max_accuracy_diff",
                0.01,
            )
        ),
        selection_metric=str(
            diagnostic_config.get(
                "selection_metric",
                mc_column,
            )
        ),
        top_k=int(
            diagnostic_config.get("top_k", 1)
        ),
    )

    diagnostics_dir = (
        Path(output_dir) / "pair_diagnostics"
    )
    diagnostics_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        diagnostics_dir
        / "pairwise_logits_with_accuracy.csv",
        index=False,
    )
    selected.to_csv(
        diagnostics_dir / "selected_pairs.csv",
        index=False,
    )

    population_figures = {
        "accuracy_vs_soga": _plot_accuracy_vs_soga(
            results,
            selected,
            wasserstein_column,
            diagnostics_dir / "population_accuracy_vs_soga.png",
        ),
        "no_marker_accuracy_vs_soga":  _plot_accuracy_vs_soga_without_marker(
            results,
            selected,
            wasserstein_column,
            diagnostics_dir / "no_marker_population_accuracy_vs_soga.png",
        ),
        "mc_vs_wasserstein": _plot_mc_vs_wasserstein(
            results,
            selected,
            mc_column,
            wasserstein_column,
            diagnostics_dir
            / "population_mc_vs_wasserstein.png",
        ),
        "no_marker_mc_vs_wasserstein": _plot_mc_vs_wasserstein_without_marker(
            results,
            selected,
            mc_column,
            wasserstein_column,
            diagnostics_dir
            / "no_marker_population_mc_vs_wasserstein.png",
        ),
    }

    case_figures = []
    case_map_diagnostics = []

    for case_number, (_, row) in enumerate(
        selected.iterrows(),
        start=1,
    ):
        figures, map_diagnostics = _create_pair_figures(
            row=row,
            case_number=case_number,
            population=population,
            data=data,
            input_gm=input_gm,
            config=config,
            diagnostics_dir=diagnostics_dir,
            mc_column=mc_column,
            wasserstein_column=wasserstein_column,
        )

        case_figures.append(figures)
        case_map_diagnostics.append(map_diagnostics)

        print(
            f"Case {case_number}: models "
            f"{int(row['_model_i'])} and "
            f"{int(row['_model_j'])}; "
            f"|ΔAcc|={row['accuracy_diff']:.4f}; "
            f"MC RMS={row[mc_column]:.4f}; "
            f"MW2={row[wasserstein_column]:.4f}"
        )

    map_diagnostics_path = save_pair_map_diagnostics(
        case_map_diagnostics,
        diagnostics_dir / "pair_map_diagnostics.csv",
    )

    print(
        f"Selected {len(selected)} pair(s) using "
        f"|ΔAcc| <= {used_threshold:.4f}."
    )
    print(
        f"Figures saved in {diagnostics_dir}"
    )

    return {
        "enabled": True,
        "results": results,
        "selected": selected,
        "accuracies": accuracies,
        "population_figures": population_figures,
        "case_figures": case_figures,
        "map_diagnostics": pd.DataFrame(case_map_diagnostics),
        "map_diagnostics_path": map_diagnostics_path,
        "output_dir": diagnostics_dir,
    }



###### Diagnostics for high dimensional datasets

def _plot_sample_discrepancy_embedding(
    *,
    embedding: np.ndarray,
    discrepancy: np.ndarray,
    maximum: float,
    output_path: Path,
) -> Path:
    """Plot discrepancies on a 2D embedding of real test samples."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 3.0))

        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=discrepancy,
            s=7,
            alpha=0.75,
            edgecolors="none",
            vmin=0.0,
            vmax=maximum,
            rasterized=True,
        )

        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        x_limits = np.quantile(embedding[:, 0], [0.005, 0.995])
        y_limits = np.quantile(embedding[:, 1], [0.005, 0.995])

        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        colorbar = fig.colorbar(
            scatter,
            ax=ax,
            fraction=0.046,
            pad=0.035,
        )
        colorbar.set_label(r"$\|f_i(x)-f_j(x)\|_2$")

        fig.tight_layout()
        return _save_png(fig, output_path)

def _create_mnist_sample_figures(
    *,
    row: pd.Series,
    case_number: int,
    model_i: Any,
    model_j: Any,
    model_i_index: int,
    model_j_index: int,
    data: Mapping[str, Any],
    input_gm: Any,
    config: Mapping[str, Any],
    diagnostics_dir: Path,
    mc_column: str,
    wasserstein_column: str,
    input_dim: int,
    output_dim: int,
) -> tuple[dict[str, Path], dict[str, float]]:
    """Create MNIST diagnostics using real test samples."""

    diagnostic_config = config.get("pair_diagnostics", {})
    x_test = _as_2d(data["X_test"])

    # Exact discrepancies on real test samples.
    direct_logits_i = _as_2d(
        mlp_logits(model_i, x_test)
    )
    direct_logits_j = _as_2d(
        mlp_logits(model_j, x_test)
    )

    direct_discrepancy = np.linalg.norm(
        direct_logits_i - direct_logits_j,
        axis=1,
    )

    # SOGA conditional discrepancies on the same real samples.
    pis, mus, sigmas = _compute_joint_soga(
        model_i,
        model_j,
        input_gm,
        config["soga"],
    )

    soga_logits_i, soga_logits_j = _conditional_soga_logits(
        pis,
        mus,
        sigmas,
        x_test,
        input_dim=input_dim,
        output_dim=output_dim,
        covariance_floor=float(
            diagnostic_config.get(
                "covariance_floor",
                1e-8,
            )
        ),
        batch_size=int(
            diagnostic_config.get(
                "conditional_batch_size",
                2048,
            )
        ),
    )

    soga_discrepancy = np.linalg.norm(
        soga_logits_i - soga_logits_j,
        axis=1,
    )

    # PCA is used only to display the input samples.
    embedding = PCA(
        n_components=2,
        svd_solver="full",
    ).fit_transform(x_test)

    #  limit the number of plotted points.
    max_points = int(
        diagnostic_config.get(
            "mnist_max_points",
            5000,
        )
    )

    rng = np.random.default_rng(
        int(diagnostic_config.get("random_seed", 0))
        + case_number
    )

    if len(x_test) > max_points:
        plot_indices = rng.choice(
            len(x_test),
            size=max_points,
            replace=False,
        )
    else:
        plot_indices = np.arange(len(x_test))

    # Shared scale between MC and SOGA.
    color_percentile = float(
        diagnostic_config.get(
            "mnist_color_percentile",
            99.0,
        )
    )
    xx, yy, smoother_indices, smoother_weights, valid_support = (
        _build_embedding_smoother(
            embedding,
            grid_size=int(
                diagnostic_config.get(
                    "mnist_embedding_grid_size",
                    180,
                )
            ),
            n_neighbors=int(
                diagnostic_config.get(
                    "mnist_smoothing_neighbors",
                    60,
                )
            ),
            support_quantile=float(
                diagnostic_config.get(
                    "mnist_support_quantile",
                    0.95,
                )
            ),
            support_multiplier=float(
                diagnostic_config.get(
                    "mnist_support_multiplier",
                    1.5,
                )
            ),
        )
    )

    direct_field = _smooth_embedding_values(
        direct_discrepancy,
        smoother_indices,
        smoother_weights,
        valid_support,
    )

    soga_field = _smooth_embedding_values(
        soga_discrepancy,
        smoother_indices,
        smoother_weights,
        valid_support,
    )
    combined = np.concatenate(
        [
            direct_discrepancy,
            soga_discrepancy,
        ]
    )
    combined_field = np.concatenate(
        [
            direct_field.compressed(),
            soga_field.compressed(),
        ]
    )

    shared_maximum = max(
        float(
            np.percentile(
                combined_field,
                diagnostic_config.get(
                    "mnist_color_percentile",
                    99.0,
                ),
            )
        ),
        np.finfo(float).eps,
    )
    prefix = diagnostics_dir / f"case_{case_number:02d}"
    paths = {
        "direct_discrepancy": _plot_smoothed_discrepancy_embedding(
            xx=xx,
            yy=yy,
            discrepancy_field=direct_field,
            maximum=shared_maximum,
            output_path=Path(
                f"{prefix}_direct_smoothed_embedding.png"
            ),
        ),
        "soga_discrepancy": _plot_smoothed_discrepancy_embedding(
            xx=xx,
            yy=yy,
            discrepancy_field=soga_field,
            maximum=shared_maximum,
            output_path=Path(
                f"{prefix}_soga_smoothed_embedding.png"
            ),
        ),
        "metrics": _plot_metrics_table(
            row,
            mc_column=mc_column,
            wasserstein_column=wasserstein_column,
            output_path=Path(
                f"{prefix}_metrics.png"
            ),
        ),
    }
    sample_diagnostics = compute_discrepancy_map_diagnostics(
        direct_discrepancy,
        soga_discrepancy,
        hotspot_fraction=float(
            diagnostic_config.get(
                "hotspot_fraction",
                0.20,
            )
        ),
    )

    valid = valid_support.ravel()

    field_diagnostics = compute_discrepancy_map_diagnostics(
        np.asarray(direct_field.filled(np.nan)).ravel()[valid],
        np.asarray(soga_field.filled(np.nan)).ravel()[valid],
        hotspot_fraction=float(
            diagnostic_config.get(
                "hotspot_fraction",
                0.20,
            )
        ),
    )

    epsilon = np.finfo(float).eps

    relative_mean_error = (
        sample_diagnostics["map_soga_mean"]
        - sample_diagnostics["map_direct_mean"]
    ) / max(
        abs(sample_diagnostics["map_direct_mean"]),
        epsilon,
    )

    symmetric_relative_mae = float(
        np.mean(
            2.0
            * np.abs(
                soga_discrepancy
                - direct_discrepancy
            )
            / (
                np.abs(soga_discrepancy)
                + np.abs(direct_discrepancy)
                + epsilon
            )
        )
    )

    map_diagnostics = {
        **{
            f"sample_{key.removeprefix('map_')}": value
            for key, value in sample_diagnostics.items()
        },
        **{
            f"smoothed_{key.removeprefix('map_')}": value
            for key, value in field_diagnostics.items()
        },
        "sample_relative_mean_error": float(relative_mean_error),
        "sample_symmetric_relative_mae": symmetric_relative_mae,
        "case": case_number,
        "model_i": model_i_index,
        "model_j": model_j_index,
        "accuracy_i": float(row["accuracy_i"]),
        "accuracy_j": float(row["accuracy_j"]),
        "accuracy_diff": float(row["accuracy_diff"]),
        "mc_logit_rms": float(row[mc_column]),
        "soga_wasserstein": float(row[wasserstein_column]),
        "visualization": "smoothed_test_sample_pca_embedding",
        "n_test_samples": len(x_test),
    }
    diagnostics_csv_path = Path(
    f"{prefix}_mnist_discrepancy_diagnostics.csv"
    )

    pd.DataFrame(
        [map_diagnostics]
    ).to_csv(
        diagnostics_csv_path,
        index=False,
    )

    paths["diagnostics_csv"] = diagnostics_csv_path
    return paths, map_diagnostics

def _build_embedding_smoother(
    embedding: np.ndarray,
    *,
    grid_size: int,
    n_neighbors: int,
    support_quantile: float,
    support_multiplier: float,
):
    """Prepare common smoothing weights on a regular 2D embedding grid."""
    embedding = np.asarray(embedding, dtype=float)

    x_limits = np.quantile(embedding[:, 0], [0.01, 0.99])
    y_limits = np.quantile(embedding[:, 1], [0.01, 0.99])

    x_margin = 0.05 * max(x_limits[1] - x_limits[0], 1e-12)
    y_margin = 0.05 * max(y_limits[1] - y_limits[0], 1e-12)

    x_axis = np.linspace(
        x_limits[0] - x_margin,
        x_limits[1] + x_margin,
        grid_size,
    )
    y_axis = np.linspace(
        y_limits[0] - y_margin,
        y_limits[1] + y_margin,
        grid_size,
    )

    xx, yy = np.meshgrid(x_axis, y_axis)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    tree = cKDTree(embedding)

    n_neighbors = min(
        max(2, int(n_neighbors)),
        len(embedding),
    )

    distances, indices = tree.query(
        grid_points,
        k=n_neighbors,
    )

    bandwidth = np.maximum(
        distances[:, -1],
        np.finfo(float).eps,
    )

    weights = np.exp(
        -0.5
        * (distances / bandwidth[:, None]) ** 2
    )

    weights /= np.sum(
        weights,
        axis=1,
        keepdims=True,
    )

    # Estimate the normal local spacing of real samples.
    sample_k = min(n_neighbors + 1, len(embedding))

    sample_distances, _ = tree.query(
        embedding,
        k=sample_k,
    )

    support_threshold = (
        np.quantile(
            sample_distances[:, -1],
            support_quantile,
        )
        * support_multiplier
    )

    valid_support = (
        distances[:, -1] <= support_threshold
    ).reshape(xx.shape)

    return xx, yy, indices, weights, valid_support
def _plot_smoothed_discrepancy_embedding(
    *,
    xx: np.ndarray,
    yy: np.ndarray,
    discrepancy_field: np.ma.MaskedArray,
    maximum: float,
    output_path: Path,
) -> Path:
    """Plot a fully coloured discrepancy field over the embedding."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.35, 3.0))

        image = ax.pcolormesh(
            xx,
            yy,
            discrepancy_field,
            shading="auto",
            vmin=0.0,
            vmax=maximum,
            rasterized=True,
        )

        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

        colorbar = fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.035,
        )
        colorbar.set_label(r"$\|f_i(x)-f_j(x)\|_2$")

        fig.tight_layout()
        return _save_png(fig, output_path)

def _smooth_embedding_values(
    values: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    valid_support: np.ndarray,
) -> np.ma.MaskedArray:
    """Apply previously computed embedding smoothing weights."""
    values = np.asarray(values, dtype=float).reshape(-1)

    smoothed = np.sum(
        weights * values[indices],
        axis=1,
    ).reshape(valid_support.shape)

    return np.ma.masked_where(
        ~valid_support,
        smoothed,
    )


def rerun_mnist_selected_pairs(
    diagnostics_dir: str | Path,
) -> None:
    """Regenerate only selected MNIST pair diagnostics.

    Expected directory:
        results/<dataset>/pair_diagnostics

    The directory must contain:
        selected_pairs.csv
    """
    import ast

    # Use the exact same imports used by main_seeds.py.
    from configs.config import CONFIG
    from datasets.loaders import load_dataset
    from experiments.population import generate_population_from_config
    from experiments.training import train_mlp
    from utils.gm_utils import prepare_input_gm

    diagnostics_dir = Path(diagnostics_dir).expanduser().resolve()
    selected_path = diagnostics_dir / "selected_pairs.csv"

    if not selected_path.is_file():
        raise FileNotFoundError(
            f"Missing selected-pairs file: {selected_path}"
        )

    selected = pd.read_csv(selected_path)

    required_columns = {
        "_model_i",
        "_model_j",
        "accuracy_i",
        "accuracy_j",
        "accuracy_diff",
    }

    missing = required_columns.difference(selected.columns)

    if missing:
        raise ValueError(
            "selected_pairs.csv is missing: "
            + ", ".join(sorted(missing))
        )

    # ---------------------------------------------------------------
    # Force the requested experiment configuration.
    # Keep all seeds and pruning settings identical to the original run.
    # ---------------------------------------------------------------

    CONFIG["dataset"]["dataset"] = "mnist"
    CONFIG["soga"]["output_mode"] = "logits"
    CONFIG["model"]["hidden_layer_sizes"] = (300, 100)

    # Protect against configurations loaded from text files.
    hidden_sizes = CONFIG["model"]["hidden_layer_sizes"]

    if isinstance(hidden_sizes, str):
        hidden_sizes = ast.literal_eval(hidden_sizes)

    if isinstance(hidden_sizes, int):
        hidden_sizes = (hidden_sizes,)
    elif isinstance(hidden_sizes, list):
        hidden_sizes = tuple(hidden_sizes)

    CONFIG["model"]["hidden_layer_sizes"] = hidden_sizes

    print("Rerunning selected MNIST pairs")
    print(f"Architecture: {hidden_sizes}")
    print(f"Selected pairs: {len(selected)}")
    print(f"Output: {diagnostics_dir}")

    # ---------------------------------------------------------------
    # Recreate only data, models, population and input GM.
    # No full pairwise loop is executed.
    # ---------------------------------------------------------------

    data = load_dataset(**CONFIG["dataset"])

    base_mlp = train_mlp(
        X_train=data["X_train"],
        y_train=data["y_train"],
        model_config=CONFIG["model"],
        output_mode="logits",
    )

    population = generate_population_from_config(
        base_mlp=base_mlp,
        population_config=CONFIG["population"],
        output_mode="logits",
        X_eval=data["X_test"],
        y_eval=data["y_test"],
    )

    input_gm = prepare_input_gm(
        data=data,
        soga_config=CONFIG["soga"],
        output_mode="logits",
    )

    diagnostic_config = CONFIG.get("pair_diagnostics", {})

    mc_column = str(
        diagnostic_config.get("mc_column", "rmse")
    )
    wasserstein_column = str(
        diagnostic_config.get(
            "wasserstein_column",
            "dist",
        )
    )

    diagnostics_rows = []

    # ---------------------------------------------------------------
    # Regenerate only the pairs already stored in selected_pairs.csv.
    # ---------------------------------------------------------------

    for case_number, (_, row) in enumerate(
        selected.iterrows(),
        start=1,
    ):
        model_i = int(row["_model_i"])
        model_j = int(row["_model_j"])

        if model_i >= len(population) or model_j >= len(population):
            raise IndexError(
                f"Pair ({model_i}, {model_j}) is invalid for "
                f"population size {len(population)}."
            )

        print(
            f"Case {case_number}: models {model_i} and {model_j}"
        )

        _, diagnostics = _create_pair_figures(
            row=row,
            case_number=case_number,
            population=population,
            data=data,
            input_gm=input_gm,
            config=CONFIG,
            diagnostics_dir=diagnostics_dir,
            mc_column=mc_column,
            wasserstein_column=wasserstein_column,
        )

        diagnostics_rows.append(diagnostics)

    diagnostics_path = save_pair_map_diagnostics(
        diagnostics_rows,
        diagnostics_dir / "pair_map_diagnostics.csv",
    )

    print(f"Saved diagnostics: {diagnostics_path}")
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Regenerate selected MNIST 300-100 logit pair diagnostics."
        )
    )

    parser.add_argument(
        "diagn_dir",
        type=Path,
        help=(
            "Path to results/<dataset>/pair_diagnostics, containing "
            "selected_pairs.csv."
        ),
    )

    args = parser.parse_args()

    rerun_mnist_selected_pairs(
        args.diagn_dir,
    )