# ''' plot results from sweep '''
from plots.plotting import plot_labels_sweep_violations,plot_sweep_boxplot
import pandas as pd
# path="results/ablations/logits/iris_logits_ablations.csv"
# ablation_df = pd.read_csv(path)
# plot_sweep_boxplot(
#     ablation_df,
#     save_path="results/ablations/logits/plots_new/iris_logits_violations.png",
# )
# path="results/ablations/logits/wine_logits_ablations.csv"
# ablation_df = pd.read_csv(path)
# plot_sweep_boxplot(
#     ablation_df,
#     save_path="results/ablations/logits/plots_new/wine_logits_violations.png",
path="results/ablations/labels/mnist_hard_labels_ablations.csv"
ablation_df = pd.read_csv(path)
plot_labels_sweep_violations(
    ablation_df,
    save_path="results/ablations/labels/plots_new/mnist_labels_violations.png",
)
# path="results/ablations/logits/mnist_logits_PCA_50_ablations.csv"
# ablation_df = pd.read_csv(path)
# plot_sweep_boxplot(
#     ablation_df,
#     save_path="results/ablations/logits/plots_new/mnist_logits_PCA_50_violations.png",
# )




# import matplotlib.pyplot as plt
# import numpy as np

# # Mean Pearson correlation across seeds
# results = [
#     ("Wine",          0.9984, 0.9793),
#     ("Iris",          0.9990, 0.9872),
#     ("PCA-MNIST",     0.9784, 0.8298),
#     ("MNIST",         0.9863, 0.8512),
#     ("Fashion-MNIST", 0.9749, 0.8736),
#     ("Binary MNIST",  0.9998, 0.9755),
# ]

# # Sort by label correlation, weakest first
# results = sorted(results, key=lambda row: row[2])

# datasets = [row[0] for row in results]
# logits = np.array([row[1] for row in results])
# labels = np.array([row[2] for row in results])
# y = np.arange(len(datasets))

# fig, ax = plt.subplots(figsize=(8, 4.6))

# # Lines connecting label and logit results for each dataset
# ax.hlines(
#     y=y,
#     xmin=labels,
#     xmax=logits,
#     linewidth=1.5,
#     alpha=0.35,
# )

# # Two output paths
# ax.scatter(
#     logits,
#     y,
#     s=75,
#     marker="o",
#     label="Logits",
#     zorder=3,
# )

# ax.scatter(
#     labels,
#     y,
#     s=85,
#     marker="^",
#     label="Labels",
#     zorder=3,
# )

# # Reference for perfect correlation
# ax.axvline(1.0, linestyle="--", linewidth=1, alpha=0.5)

# ax.set_yticks(y)
# ax.set_yticklabels(datasets)

# ax.set_xlim(0.80, 1.01)
# ax.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])

# ax.tick_params(axis="y", labelsize=13)
# ax.set_xlabel("Pearson correlation", fontsize=14)
# ax.set_title(
#     "Agreement between Wasserstein distance\n"
#     "and empirical model discrepancy"
# )

# ax.grid(axis="x", alpha=0.25)
# ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
# # Remove unnecessary borders
# ax.spines["top"].set_visible(False)
# ax.spines["right"].set_visible(False)
# ax.spines["left"].set_visible(False)

# fig.tight_layout()

# # Vector format is preferable for LaTeX
# fig.savefig("results/pearson_dumbbell.png", dpi=300, bbox_inches="tight")

# plt.show()