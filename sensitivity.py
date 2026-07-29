'''
Use for sensitivity analysis across the number of components in input and the number of 
SOGA components. (produces heatmaps)
'''


from configs.config import CONFIG
from datasets.loaders import load_dataset
from experiments.training import train_mlp_classifier
from experiments.population import generate_population_from_config
from experiments.pairwise_logits import add_mc_logits


from experiments.pairwise_hard_labels import (
    run_surrogate_hard_labels_vs_disagreement,
    summarize_bound_violations,
)
from plots.plotting import save_heatmap,format_architecture
import numpy as np
import pandas as pd
from pathlib import Path

from utils.gm_utils import fit_gaussian_mixture_sensitivity,stabilize_input_gm


from pathlib import Path




def main():
    
    data = load_dataset(**CONFIG["dataset"])

    mlp = train_mlp_classifier(
        X_train=data["X_train"],
        y_train=data["y_train"],
        model_config=CONFIG["model"],
    )

    population = generate_population_from_config(
        base_mlp=mlp,
        population_config=CONFIG["population"],
        X_eval=data["X_test"],
        y_eval=data["y_test"],
    )

    records = []

    max_input_dim = CONFIG["sensitivity"]["max_input_dim"]
    max_components = CONFIG["sensitivity"]["max_n_sensitivity_tests"]
    n_ablations_soga = CONFIG["sensitivity"]["n_ablations_soga"]
    n_ablations_input_dim = CONFIG["sensitivity"]["n_ablations_input_dim"]
    n_values = np.unique(np.round(np.linspace(1, max_components, n_ablations_soga)).astype(int))
    n_inp_dims = np.unique(np.round(np.linspace(1, max_input_dim, n_ablations_input_dim)).astype(int))
    input_gms = {}

    for in_dim in n_inp_dims:
        print(f"pre-fitting GM for input dimension: {in_dim}/{n_inp_dims}")
        input_gm = fit_gaussian_mixture_sensitivity(
                data["X_train"],
                n_components=in_dim,
        )

        input_gm = stabilize_input_gm(input_gm)
        input_gms[in_dim] = input_gm

        print(f"GM fitted successfully for input dimension {in_dim}")

    print("starting sensitivity analysis. Total number of tested cases:", n_ablations_input_dim * n_ablations_soga)
    records = []

    for in_dim in n_inp_dims:
        print(f"input dimension: {in_dim}/{n_inp_dims}")

        input_gm = input_gms[in_dim]

        _, population_with_mc = add_mc_logits(
            population=population,
            input_dim=in_dim,
            n_mc_samples=CONFIG["mc"]["n_samples"],
            random_seed=CONFIG["mc"]["random_seed"],
            input_gm=input_gm,
        )

        if CONFIG["soga"]["output_mode"] != "hard_labels":
            print(
                "warning: only hard_labels output mode is supported for "
                "sensitivity analysis. Switching to hard_labels mode..."
            )

        for n in n_values:
            results, _ = run_surrogate_hard_labels_vs_disagreement(
                population=population_with_mc,
                n_pruned_soga=n,
                input_gm=input_gm,
                max_pairs=CONFIG["pairwise"]["max_pairs"],
                random_seed=CONFIG["pairwise"]["random_seed"],
                error_tolerance=CONFIG["soga"]["error_tolerance"],
                cov_threshold=CONFIG["soga"].get("cov_threshold", 1e-3),
                n_components_tournament=n,
                binary_labels=CONFIG["dataset"].get("binary_labels", False),
            )

            summary = summarize_bound_violations(results).iloc[0]

            records.append({
                "in_dim": in_dim,
                "n": n,
                "pct_violations": summary["% of violations"],
                "avg_violation_when_violated": summary["avg violation when violated"],
            })


        # SAVE RESULTS

        df = pd.DataFrame(records)

        results_dir = Path(__file__).resolve().parent / "results"
        sensitivity_dir = results_dir / "sensitivity"
        figures_dir = sensitivity_dir / "figures"
        data_dir = sensitivity_dir / "data"

        figures_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        dataset_name = str(CONFIG["dataset"]["dataset"])
        arch_name = format_architecture(CONFIG["model"]["hidden_layer_sizes"])
        if CONFIG["dataset"]["binary_labels"]==False:
            stem = f"heatmap_{dataset_name}_{arch_name}"
        else:
            stem = f"heatmap_{dataset_name}_binary_{arch_name}"
        data_path = data_dir / f"{stem}.csv"
        df.to_csv(data_path, index=False)

        pct_heatmap = df.pivot(
            index="in_dim",
            columns="n",
            values="pct_violations",
        )

        avg_heatmap = df.pivot(
            index="in_dim",
            columns="n",
            values="avg_violation_when_violated",
        )

        save_heatmap(
            pct_heatmap,
            figures_dir / f"{stem}_pct_violations.png",
            colorbar_label="% violations",
        )

        save_heatmap(
            avg_heatmap,
            figures_dir / f"{stem}_avg_violation_when_violated.png",
            colorbar_label="Avg violation when violated",)





if __name__ == "__main__":
    main()