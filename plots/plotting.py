from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from plots.plot_utils import PAPER_COLOR, _apply_paper_style, plot_scatter


def plot_surrogate_joint_gm_vs_mee(results):
    results = results.copy()

    results_dir = Path(__file__).resolve().parents[1] / "results"


    plot_scatter(
        results,
        x="dist",
        y="rmse",
        xlabel="Wasserstein distance",
        ylabel="MC RMSD",
    )

    pruning_gap = np.abs(results["n_pruned_i"] - results["n_pruned_j"])

    plot_scatter(
        results,
        x="dist",
        y="rmse",
        xlabel="Wasserstein distance",
        ylabel="MC RMSD",
        color=pruning_gap,
        color_label="Abs. pruning gap",
        save_path=results_dir / "gm_distance_vs_rmsd_pruning_gap.png",
    )


def plot_surrogate_hard_labels_vs_disagreement(results):
    results = results.copy()

    results_dir = Path(__file__).resolve().parents[1] / "results"

    # print_summary_and_correlations(results, ["dist", "disagreement"])

    plot_scatter(
        results,
        x="dist",
        y="disagreement",
        xlabel="Wasserstein distance",
        ylabel="MC disagreement rate",
    )

    pruning_gap = np.abs(results["n_pruned_i"] - results["n_pruned_j"])

    plot_scatter(
        results,
        x="dist",
        y="disagreement",
        xlabel="Wasserstein distance",
        ylabel="MC disagreement rate",
        color=pruning_gap,
        color_label="Abs. pruning gap",
        save_path=results_dir / "hard_label_gm_distance_vs_disagreement_pruning_gap.png",
    )

def plot_surrogate_hard_labels_vs_accuracy_diff(results):
    results = results.copy()

    results_dir = Path(__file__).resolve().parents[1] / "results"

    # print_summary_and_correlations(results, ["wasserstein", "accuracy_diff"])

    plot_scatter(
        results,
        x="wasserstein",
        y="accuracy_diff",
        xlabel="Wasserstein distance",
        ylabel="Absolute accuracy difference",
        save_path=results_dir / "hard_label_wasserstein_vs_accuracy_diff.png",
    )


def plot_logits_resolution_sweep_summary(results, save_path=None):
    results = results.copy()
    if results.empty:
        return

    grouped = results.groupby("K", sort=True)

    summary = grouped["absolute_error"].mean().reset_index(name="mean_absolute_error")
    summary["spearman_correlation"] = grouped.apply(
        lambda frame: frame["wasserstein"].corr(frame["rmse"], method="spearman")
    ).to_numpy()

    fig, ax_left = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    ax_right = ax_left.twinx()

    left_line = ax_left.plot(
        summary["K"],
        summary["mean_absolute_error"],
        color=PAPER_COLOR,
        marker="o",
        linewidth=1.4,
        markersize=5,
        label="Mean absolute error",
    )
    right_line = ax_right.plot(
        summary["K"],
        summary["spearman_correlation"],
        color="#5f6f7a",
        marker="s",
        linewidth=1.4,
        markersize=5,
        label="Spearman correlation",
    )

    ax_left.set_xlabel("Number of components", fontsize=11)
    ax_left.set_ylabel("Mean absolute error |W - RMSE|", fontsize=11)
    ax_right.set_ylabel("Spearman correlation", fontsize=11)
    # ax_right.set_ylim(-1.05, 1.05)

    _apply_paper_style(ax_left)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["right"].set_linewidth(0.8)
    ax_right.tick_params(axis="y", which="major", labelsize=10, width=0.8)
    ax_right.grid(False)

    lines = left_line + right_line
    labels = [line.get_label() for line in lines]
    ax_left.legend(
        lines,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=2,
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_logits_resolution_sweep_boxplot(results, save_path=None):
    results = results.copy()
    if results.empty:
        return

    k_values = np.sort(results["K"].unique())
    grouped = [
        results.loc[results["K"] == k, "absolute_error"].dropna().to_numpy()
        for k in k_values
    ]

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=150)
    boxplot = ax.boxplot(
        grouped,
        positions=np.arange(1, len(k_values) + 1),
        widths=0.6,
        patch_artist=True,
        showfliers=False,
    )

    for patch in boxplot["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor(PAPER_COLOR)
        patch.set_linewidth(0.9)

    for median in boxplot["medians"]:
        median.set_color(PAPER_COLOR)
        median.set_linewidth(1.2)

    for whisker in boxplot["whiskers"]:
        whisker.set_color(PAPER_COLOR)
        whisker.set_linewidth(0.9)

    for cap in boxplot["caps"]:
        cap.set_color(PAPER_COLOR)
        cap.set_linewidth(0.9)

    ax.set_xticks(np.arange(1, len(k_values) + 1))
    ax.set_xticklabels([str(int(k)) for k in k_values])
    ax.set_xlabel("Number of components", fontsize=11)
    ax.set_ylabel("Absolute error |W - RMSE|", fontsize=11)

    _apply_paper_style(ax)

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_hard_labels_resolution_sweep_summary(results, save_path=None):
    results = results.copy()
    if results.empty:
        return

    grouped = results.groupby("K", sort=True)

    summary = grouped["absolute_error_wasserstein_vs_disagreement"].mean().reset_index(
        name="mean_absolute_error"
    )
    summary["spearman_correlation"] = grouped.apply(
        lambda frame: frame["wasserstein"].corr(frame["disagreement"], method="spearman")
    ).to_numpy()

    fig, ax_left = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    ax_right = ax_left.twinx()

    left_line = ax_left.plot(
        summary["K"],
        summary["mean_absolute_error"],
        color=PAPER_COLOR,
        marker="o",
        linewidth=1.4,
        markersize=5,
        label="Mean absolute error",
    )
    right_line = ax_right.plot(
        summary["K"],
        summary["spearman_correlation"],
        color="#5f6f7a",
        marker="s",
        linewidth=1.4,
        markersize=5,
        label="Spearman correlation",
    )

    ax_left.set_xlabel("Number of components", fontsize=11)
    ax_left.set_ylabel(r"Mean absolute error $|W^2/2 - \mathrm{disagreement}|$", fontsize=11)
    ax_right.set_ylabel("Spearman correlation", fontsize=11)
    # ax_right.set_ylim(-1.05, 1.05)

    _apply_paper_style(ax_left)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["right"].set_linewidth(0.8)
    ax_right.tick_params(axis="y", which="major", labelsize=10, width=0.8)
    ax_right.grid(False)

    lines = left_line + right_line
    labels = [line.get_label() for line in lines]
    ax_left.legend(
        lines,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=2,
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_hard_labels_resolution_sweep_boxplot(results, save_path=None):
    results = results.copy()
    if results.empty:
        return

    k_values = np.sort(results["K"].unique())
    grouped = [
        results.loc[results["K"] == k, "absolute_error_wasserstein_vs_disagreement"]
        .dropna()
        .to_numpy()
        for k in k_values
    ]

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=150)
    boxplot = ax.boxplot(
        grouped,
        positions=np.arange(1, len(k_values) + 1),
        widths=0.6,
        patch_artist=True,
        showfliers=False,
    )

    for patch in boxplot["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor(PAPER_COLOR)
        patch.set_linewidth(0.9)

    for median in boxplot["medians"]:
        median.set_color(PAPER_COLOR)
        median.set_linewidth(1.2)

    for whisker in boxplot["whiskers"]:
        whisker.set_color(PAPER_COLOR)
        whisker.set_linewidth(0.9)

    for cap in boxplot["caps"]:
        cap.set_color(PAPER_COLOR)
        cap.set_linewidth(0.9)

    ax.set_xticks(np.arange(1, len(k_values) + 1))
    ax.set_xticklabels([str(int(k)) for k in k_values])
    ax.set_xlabel("Number of components", fontsize=11)
    ax.set_ylabel(r"Mean absolute error $|W^2/2 - \mathrm{disagreement}|$", fontsize=11)
    _apply_paper_style(ax)

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def format_architecture(hidden_layer_sizes):
    # e.g. (30, 10) -> "30_10"
    if isinstance(hidden_layer_sizes, (list, tuple, np.ndarray)):
        return "_".join(str(x) for x in hidden_layer_sizes)
    return str(hidden_layer_sizes)


def save_heatmap(
    matrix,
    save_path,
    colorbar_label,
    xlabel="SOGA components",
    ylabel="Input components",
):
    fig, ax = plt.subplots(figsize=(6, 4.5))

    im = ax.imshow(
        matrix.values,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)

    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(labelsize=10)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label, fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_sweep_boxplot(results, save_path=None,y_label=None):
    results = results.copy()

    if results.empty:
        return

    results = results.sort_values("n_components")

    box_stats = [
        {
            "label": str(int(row["n_components"])),
            "q1": row["q1"],
            "med": row["median"],
            "q3": row["q3"],
            "whislo": row["lower_whisker"],
            "whishi": row["upper_whisker"],
            "fliers": [],
        }
        for _, row in results.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=150)

    boxplot = ax.bxp(
        box_stats,
        widths=0.6,
        patch_artist=True,
        showfliers=False,
    )

    for patch in boxplot["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor(PAPER_COLOR)
        patch.set_linewidth(0.9)

    for median in boxplot["medians"]:
        median.set_color(PAPER_COLOR)
        median.set_linewidth(1.2)

    for whisker in boxplot["whiskers"]:
        whisker.set_color(PAPER_COLOR)
        whisker.set_linewidth(0.9)

    for cap in boxplot["caps"]:
        cap.set_color(PAPER_COLOR)
        cap.set_linewidth(0.9)

    ax.set_xlabel("Number of components", fontsize=11)
    if y_label is not None:
        ax.set_ylabel(y_label, fontsize=11)
    else:
        ax.set_ylabel("Absolute error |W - RMSE|", fontsize=11)

    _apply_paper_style(ax)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    plt.show()
    plt.close(fig)



def plot_labels_sweep_violations(results, save_path=None):
    summary = results.copy()

    fig, ax_left = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    ax_right = ax_left.twinx()

    left_line = ax_left.plot(
        summary["n_components"],
        summary["% of violations"],
        color=PAPER_COLOR,
        marker="o",
        linewidth=1.4,
        markersize=5,
        label="% of violations",
    )
    right_line = ax_right.plot(
        summary["n_components"],
        summary["avg violation when violated"],
        color="#5f6f7a",
        marker="s",
        linewidth=1.4,
        markersize=5,
        label="Avg. violation",
    )

    ax_left.set_xlabel("Number of components", fontsize=15)
    ax_left.set_ylabel("% of violations", fontsize=15)
    ax_right.set_ylabel("Avg. violation", fontsize=15)
    # ax_right.set_ylim(-1.05, 1.05)

    _apply_paper_style(ax_left)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["right"].set_linewidth(0.8)
    ax_right.tick_params(axis="y", which="major", labelsize=10, width=0.8)
    ax_right.grid(False)

    lines = left_line + right_line
    labels = [line.get_label() for line in lines]
    ax_left.legend(
        lines,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=2,
        fontsize=13,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)