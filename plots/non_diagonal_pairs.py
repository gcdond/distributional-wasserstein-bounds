from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import norm
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.Wasserstein_functions import GW2_fast
from experiments.pairwise_surrogate import joint_gm_from_two_sklearn_relu_mlps

OUTPUT_ROOT = PROJECT_ROOT / "results" / "diagonal_diagnostics"


def _split_joint(pis, mus, sigmas, input_dim, output_dim):
    x = np.arange(input_dim)
    y0 = np.arange(input_dim, input_dim + output_dim)
    y1 = np.arange(input_dim + output_dim, input_dim + 2 * output_dim)
    i0, i1 = np.r_[x, y0], np.r_[x, y1]
    return (
        pis.copy(), mus[:, i0], sigmas[:, i0][:, :, i0],
        pis.copy(), mus[:, i1], sigmas[:, i1][:, :, i1],
    )


def _sqrt_psd(a):
    values, vectors = np.linalg.eigh(0.5 * (a + a.T))
    return (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T


def _gaussian_block_costs(mu0, mu1, s0, s1, blocks):
    """Coordinate costs under a canonical optimal Gaussian coupling."""
    h0, h1 = _sqrt_psd(s0), _sqrt_psd(s1)
    u, _, vt = np.linalg.svd(h1 @ h0, full_matrices=False)
    cross = h0 @ (u @ vt).T @ h1
    out = []
    for idx in blocks:
        idx = np.asarray(idx)
        dm = mu0[idx] - mu1[idx]
        c = dm @ dm + np.trace(s0[np.ix_(idx, idx)]) + np.trace(s1[np.ix_(idx, idx)])
        c -= 2.0 * np.trace(cross[np.ix_(idx, idx)])
        out.append(max(0.0, float(c)))
    return out


def _same_input_cost(pis, mus, sigmas, input_dim, output_dim):
    a = np.arange(input_dim, input_dim + output_dim)
    b = np.arange(input_dim + output_dim, input_dim + 2 * output_dim)
    total = 0.0
    for w, m, s in zip(pis, mus, sigmas):
        dm = m[a] - m[b]
        c = dm @ dm + np.trace(s[np.ix_(a, a)]) + np.trace(s[np.ix_(b, b)])
        c -= 2.0 * np.trace(s[np.ix_(a, b)])
        total += w * max(0.0, float(c))
    return float(total)


def _ellipse(ax, mean, cov, **kwargs):
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    ax.add_patch(Ellipse(mean, 2 * np.sqrt(max(values[0], 0)),
                         2 * np.sqrt(max(values[1], 0)), angle=angle,
                         fill=False, **kwargs))


def _annotated_heatmap(ax, values, title, fmt=".3f"):
    image = ax.imshow(values, aspect="equal")
    ax.set_title(title)
    ax.set_xlabel("Model j component")
    ax.set_ylabel("Model i component")
    ax.set_xticks(range(values.shape[1]), np.arange(1, values.shape[1] + 1))
    ax.set_yticks(range(values.shape[0]), np.arange(1, values.shape[0] + 1))
    threshold = 0.5 * (float(values.min()) + float(values.max()))
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            ax.text(c, r, format(values[r, c], fmt), ha="center", va="center",
                    color="white" if values[r, c] > threshold else "black", fontsize=7)
    return image


def _plot_heatmaps(wstar, cost, cost_x, cost_y, title, path):
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for ax, values, name in zip(
        axes.ravel(), [wstar, cost, cost_x, cost_y],
        ["Optimal plan", "Joint component cost", "Input contribution", "Output contribution"],
    ):
        image = _annotated_heatmap(ax, values, name)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _project_components(means, covariances):
    dim = means.shape[1]
    if dim == 1:
        return means, covariances, None
    pca = PCA(n_components=2).fit(means)
    projected_means = pca.transform(means)
    projected_covs = np.asarray([pca.components_ @ c @ pca.components_.T for c in covariances])
    return projected_means, projected_covs, pca


def _plot_output_marginals(pi0, my0, sy0, pi1, my1, sy1, wstar, path):
    output_dim = my0.shape[1]
    if output_dim == 1:
        std0 = np.sqrt(np.clip(sy0[:, 0, 0], 1e-12, None))
        std1 = np.sqrt(np.clip(sy1[:, 0, 0], 1e-12, None))
        lo = min(np.min(my0[:, 0] - 4 * std0), np.min(my1[:, 0] - 4 * std1))
        hi = max(np.max(my0[:, 0] + 4 * std0), np.max(my1[:, 0] + 4 * std1))
        grid = np.linspace(lo, hi, 600)
        d0 = sum(w * norm.pdf(grid, m, s) for w, m, s in zip(pi0, my0[:, 0], std0))
        d1 = sum(w * norm.pdf(grid, m, s) for w, m, s in zip(pi1, my1[:, 0], std1))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(grid, d0, label="Model i")
        ax.plot(grid, d1, label="Model j")
        for k, (m0, m1) in enumerate(zip(my0[:, 0], my1[:, 0]), 1):
            ax.axvline(m0, alpha=.25, linestyle="--")
            ax.axvline(m1, alpha=.25, linestyle=":")
            ax.text(m0, ax.get_ylim()[1] * .92, f"i{k}", ha="center", fontsize=7)
            ax.text(m1, ax.get_ylim()[1] * .82, f"j{k}", ha="center", fontsize=7)
        ax.set_xlabel("Logit")
        ax.set_ylabel("Density")
        ax.set_title("Output marginal Gaussian mixtures")
        ax.legend()
    else:
        all_means = np.vstack([my0, my1])
        all_covs = np.concatenate([sy0, sy1])
        pm, pc, _ = _project_components(all_means, all_covs)
        p0, p1 = pm[:len(my0)], pm[len(my0):]
        c0, c1 = pc[:len(my0)], pc[len(my0):]
        fig, ax = plt.subplots(figsize=(6, 5))
        for k in range(len(pi0)):
            _ellipse(ax, p0[k], c0[k], linewidth=1.5)
            _ellipse(ax, p1[k], c1[k], linewidth=1.5, linestyle="--")
            ax.scatter(*p0[k], marker="o")
            ax.scatter(*p1[k], marker="x")
            ax.text(*p0[k], f" i{k + 1}", fontsize=8)
            ax.text(*p1[k], f" j{k + 1}", fontsize=8)
        max_flow = max(float(wstar.max()), 1e-12)
        for a, b in zip(*np.where(wstar > 1e-8)):
            ax.annotate("", xy=p1[b], xytext=p0[a],
                        arrowprops={"arrowstyle": "->", "alpha": .55,
                                    "linewidth": .5 + 3 * wstar[a, b] / max_flow})
        ax.set_xlabel("Output PC1")
        ax.set_ylabel("Output PC2")
        ax.set_title("Output components and joint MW$_2$ plan")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _output_label(mean):
    return int(mean[0] >= 0) if len(mean) == 1 else int(np.argmax(mean))


def _plot_input_reassignment(mx, sx, my0, my1, wstar, path):
    pm, pc, _ = _project_components(mx, sx)
    if mx.shape[1] == 1:
        pm = np.c_[pm[:, 0], np.zeros(len(pm))]
        pc = np.asarray([np.diag([c[0, 0], 1e-6]) for c in pc])
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(len(mx)):
        _ellipse(ax, pm[k], pc[k], linewidth=1.5)
        ax.scatter(*pm[k])
        ax.text(pm[k, 0], pm[k, 1],
                f" {k + 1}\ni:{_output_label(my0[k])} j:{_output_label(my1[k])}", fontsize=8)
    max_flow = max(float(wstar.max()), 1e-12)
    for a, b in zip(*np.where((wstar > 1e-8) & (~np.eye(len(wstar), dtype=bool)))):
        ax.annotate("", xy=pm[b], xytext=pm[a],
                    arrowprops={"arrowstyle": "->", "alpha": .65,
                                "linewidth": .5 + 4 * wstar[a, b] / max_flow})
    ax.set_xlabel("Input PC1")
    ax.set_ylabel("Input PC2")
    ax.set_title("Cross-component reassignment in input space")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_non_diagonal_pair_diagnostics(
    results: pd.DataFrame,
    population: Sequence[Any],
    input_dim: int,
    output_dim: int,
    input_gm: Any,
    config: Mapping[str, Any],
):
    """Analyze the four-component logit pair with maximum diagonal gain."""
    if config["soga"]["output_mode"] != "regression":
        return None
    n_components=config["soga"]["n_pruned_soga"]

    candidates = results.loc[~results["is_diag"]].copy()
    candidates["diag_cost"] = candidates["gw2"] + candidates["diagonal_gain"]
    positive = candidates["diag_cost"] > max(1e-12, 1e-8 * candidates["diag_cost"].median())
    candidates = candidates.loc[positive]
    if candidates.empty:
        print("No non-diagonal pair available for diagnostics.")
        return None

    row = candidates.sort_values(
        ["diagonal_gain_rel", "diagonal_gain", "off_diag_mass"],
        ascending=False,
    ).iloc[0]
    i, j = int(row["i"]), int(row["j"])
    model_i, model_j = population[i]["mlp"], population[j]["mlp"]

    pis, mus, sigmas = joint_gm_from_two_sklearn_relu_mlps(
        model_i, model_j, n_components=n_components, input_gm=input_gm,
        error_tolerance=float(config["soga"].get("error_tolerance", 1e-4)),
        cov_threshold=config["soga"].get("cov_threshold"),
        drop_hidden_after_logits=True,
    )[:3]
    pis, mus, sigmas = map(np.asarray, (pis, mus, sigmas))
    if mus.shape != (4, input_dim + 2 * output_dim):
        raise ValueError(f"Expected joint means shape (4, {input_dim + 2 * output_dim}), got {mus.shape}.")

    pi0, mu0, s0, pi1, mu1, s1 = _split_joint(pis, mus, sigmas, input_dim, output_dim)
    wstar, optimal_cost, cost = GW2_fast(pi0, pi1, mu0, mu1, s0, s1, return_M=True)
    diag_plan = np.diag(pi0)
    diag_cost = float(np.sum(diag_plan * cost))

    x_idx = np.arange(input_dim)
    y_idx = np.arange(input_dim, input_dim + output_dim)
    cost_x, cost_y = np.zeros_like(cost), np.zeros_like(cost)
    for a in range(4):
        for b in range(4):
            cost_x[a, b], cost_y[a, b] = _gaussian_block_costs(
                mu0[a], mu1[b], s0[a], s1[b], (x_idx, y_idx)
            )
    residual = float(np.max(np.abs(cost - cost_x - cost_y)))

    optimal_x, optimal_y = float(np.sum(wstar * cost_x)), float(np.sum(wstar * cost_y))
    diagonal_x, diagonal_y = float(np.sum(diag_plan * cost_x)), float(np.sum(diag_plan * cost_y))
    output_saving = diagonal_y - optimal_y
    input_penalty = optimal_x - diagonal_x
    same_input = _same_input_cost(pis, mus, sigmas, input_dim, output_dim)

    mx, sx = mus[:, :input_dim], sigmas[:, :input_dim, :input_dim]
    my0 = mus[:, input_dim:input_dim + output_dim]
    my1 = mus[:, input_dim + output_dim:input_dim + 2 * output_dim]
    sy0 = sigmas[:, input_dim:input_dim + output_dim, input_dim:input_dim + output_dim]
    sy1 = sigmas[:, input_dim + output_dim:input_dim + 2 * output_dim,
                 input_dim + output_dim:input_dim + 2 * output_dim]

    w_y, output_mw2, output_cost = GW2_fast(pi0, pi1, my0, my1, sy0, sy1, return_M=True)
    w_x, input_mw2, input_cost = GW2_fast(pi0, pi1, mx, mx, sx, sx, return_M=True)

    q = np.divide(wstar, pi0[:, None], out=np.zeros_like(wstar), where=pi0[:, None] > 0)
    rows = []
    for a in range(4):
        target = int(np.argmax(wstar[a]))
        opt_x_a, opt_y_a = float(wstar[a] @ cost_x[a]), float(wstar[a] @ cost_y[a])
        diag_x_a, diag_y_a = float(pi0[a] * cost_x[a, a]), float(pi0[a] * cost_y[a, a])
        entropy = -float(np.sum(q[a] * np.log(np.clip(q[a], 1e-15, None))))
        rows.append({
            "source_component": a + 1,
            "weight": pi0[a],
            "dominant_target": target + 1,
            "dominant_flow": wstar[a, target],
            "off_diagonal_mass": np.sum(wstar[a]) - wstar[a, a],
            "row_entropy": entropy,
            "output_saving": diag_y_a - opt_y_a,
            "input_penalty": opt_x_a - diag_x_a,
            "net_gain": (diag_y_a - opt_y_a) - (opt_x_a - diag_x_a),
        })
    component_df = pd.DataFrame(rows)

    dataset = str(config["dataset"]["dataset"])
    seed = config["model"].get("random_state", "na")
    out = OUTPUT_ROOT / f"{dataset}_seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset": dataset,
        "seed": seed,
        "population_i": i,
        "population_j": j,
        "model_id_i": row.get("model_id_i", i),
        "model_id_j": row.get("model_id_j", j),
        "n_pruned_i": row.get("n_pruned_i", np.nan),
        "n_pruned_j": row.get("n_pruned_j", np.nan),
        "same_input_cost": same_input,
        "component_diagonal_cost": diag_cost,
        "mw2_squared": optimal_cost,
        "mw2": np.sqrt(max(optimal_cost, 0.0)),
        "diagonal_gain": diag_cost - optimal_cost,
        "diagonal_gain_rel": (diag_cost - optimal_cost) / diag_cost if diag_cost > 0 else 0.0,
        "off_diagonal_mass": float(wstar.sum() - np.trace(wstar)),
        "diagonal_input_cost": diagonal_x,
        "optimal_input_cost": optimal_x,
        "diagonal_output_cost": diagonal_y,
        "optimal_output_cost": optimal_y,
        "input_penalty": input_penalty,
        "output_saving": output_saving,
        "net_gain_check": output_saving - input_penalty,
        "output_only_mw2_squared": output_mw2,
        "input_only_mw2_squared": input_mw2,
        "plan_frobenius_distance_to_output_plan": float(np.linalg.norm(wstar - w_y)),
        "cost_split_max_residual": residual,
    }
    pd.DataFrame([summary]).to_csv(out / "selected_pair_summary.csv", index=False)
    component_df.to_csv(out / "component_diagnostics.csv", index=False)
    np.savez_compressed(
        out / "transport_matrices.npz", weights=pi0, wstar=wstar,
        diagonal_plan=diag_plan, conditional_plan=q, cost=cost,
        input_cost=cost_x, output_cost=cost_y, output_only_plan=w_y,
        output_only_cost=output_cost, input_only_plan=w_x, input_only_cost=input_cost,
        joint_weights=pis, joint_means=mus, joint_covariances=sigmas,
    )

    title = (f"Models {summary['model_id_i']}–{summary['model_id_j']} | "
             f"gain={100 * summary['diagonal_gain_rel']:.2f}% | "
             f"off-diagonal mass={summary['off_diagonal_mass']:.3f}")
    _plot_heatmaps(wstar, cost, cost_x, cost_y, title, out / "component_transport_heatmaps.png")
    _plot_output_marginals(pi0, my0, sy0, pi1, my1, sy1, wstar,
                           out / "output_marginal_geometry.png")
    _plot_input_reassignment(mx, sx, my0, my1, wstar,
                             out / "input_component_reassignment.png")

    print(f"Saved non-diagonal diagnostics to {out}")
    return summary
