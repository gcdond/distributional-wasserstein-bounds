''' plot results from sweep '''
from plots.plotting import plot_labels_sweep_violations
import pandas as pd
path="results/ablations/labels/mnist_hard_labels_PCA_50_ablations.csv"
ablation_df = pd.read_csv(path)
plot_labels_sweep_violations(
    ablation_df,
    save_path="results/ablations/labels/plots/mnist_hard_labels_PCA_50_violations.png",
)