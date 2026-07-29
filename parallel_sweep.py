"""
Script for running parallel ablation experiments, varying the maximum number of mixture components allowed.
"""


from configs.config import CONFIG
from datasets.loaders import load_dataset
from experiments.training import train_mlp_classifier
from experiments.population import generate_population_from_config
from experiments.pairwise_logits import add_mc_logits
from utils.mlp_params import get_input_output_dim_from_mlp
from utils.mlp_forward import mlp_logits
from plots.plotting import (
    plot_labels_sweep_violations,
    plot_sweep_boxplot,
)
from utils.gm_utils import prepare_input_gm
from components_sweep.parallel_sweep_helpers import (
    apply_args_to_config,
    build_ablation_paths,
    build_results_dir,
    parse_args,
    run_hard_label_ablations,
    run_logits_ablations,
    set_thread_limit,
)
import numpy as np
import pandas as pd
from pathlib import Path


args = parse_args()
set_thread_limit(args.threads)
apply_args_to_config(args)


def main():
    #dataset loading and MLP training
    data = load_dataset(**CONFIG["dataset"])

    mlp = train_mlp_classifier(
        X_train=data["X_train"],
        y_train=data["y_train"],
        model_config=CONFIG["model"],
    )
    input_dim, output_dim = get_input_output_dim_from_mlp(mlp)
    #create a population of MLPs from the base MLP 
    population = generate_population_from_config(
        base_mlp=mlp,
        population_config=CONFIG["population"],
        output_mode=CONFIG["soga"]["output_mode"],
        X_eval=data["X_test"],
        y_eval=data["y_test"],
    )

    # Fit once on the training set and reuse the same GM for both MC and SOGA.
    input_gm = prepare_input_gm(
    data=data,
    soga_config=CONFIG["soga"],
    output_mode=CONFIG["soga"]["output_mode"],
    )   
    # Run MC simulations to get logits for each MLP in the population
    _, population = add_mc_logits(
            population=population,
            input_dim=input_dim,
            n_mc_samples=CONFIG["mc"]["n_samples"],
            random_seed=CONFIG["mc"]["random_seed"],
            input_gm=input_gm,
        )
    


    # ------------------------------------------------------------------------
    #---------------------------LOGITS experiments------------------------------------
    #------------------------------------------------------------------------





    n_ablations=CONFIG["sensitivity"]["n_ablations_soga"]
    max_components=CONFIG["sensitivity"]["max_n_sensitivity_tests"]
    ablation_values = np.linspace(1, max_components, n_ablations, dtype=int).tolist()

    if CONFIG["soga"]["output_mode"] == "logits":
        for item in population:
            item["test_logits"] = mlp_logits(item["mlp"], data["X_test"])

        results_dir = build_results_dir(Path(__file__).resolve().parent, "logits")
        results_dir.mkdir(parents=True, exist_ok=True)

        ablation_records = run_logits_ablations(
            population=population,
            input_dim=input_dim,
            output_dim=output_dim,
            input_gm=input_gm,
            X_test=data["X_test"],
            ablation_values=ablation_values,
            max_pairs=CONFIG["pairwise"]["max_pairs"],
            random_seed=CONFIG["pairwise"]["random_seed"],
            error_tolerance=CONFIG["soga"].get("error_tolerance", 1e-4),
            workers=args.workers,
        )

        ablation_df = pd.DataFrame(ablation_records)
        ablation_path, _, sweep_path, _ = build_ablation_paths(
            results_dir,
            CONFIG["dataset"]["dataset"],
            CONFIG["soga"]["output_mode"],
            pca_components=CONFIG["dataset"]["PCA_components"],
            binary_labels=CONFIG["dataset"]["binary_labels"],
        )
        ablation_df.to_csv(ablation_path, index=False)
        plot_sweep_boxplot(
            ablation_df,
            save_path=sweep_path,
        )
        print(f"Saved ablation results to {ablation_path}")


    elif CONFIG["soga"]["output_mode"] == "hard_labels":
        results_dir = build_results_dir(Path(__file__).resolve().parent, "labels")
        results_dir.mkdir(parents=True, exist_ok=True)

        ablation_records = run_hard_label_ablations(
            population=population,
            input_gm=input_gm,
            X_test=data["X_test"],
            ablation_values=ablation_values,
            max_pairs=CONFIG["pairwise"]["max_pairs"],
            random_seed=CONFIG["pairwise"]["random_seed"],
            error_tolerance=CONFIG["soga"]["error_tolerance"],
            cov_threshold=CONFIG["soga"].get("cov_threshold", 1e-3),
            binary_labels=CONFIG["dataset"].get("binary_labels", False),
            workers=args.workers,
        )

        ablation_df = pd.DataFrame(ablation_records)
        ablation_path, _, sweep_path, violations_path = build_ablation_paths(
            results_dir,
            CONFIG["dataset"]["dataset"],
            CONFIG["soga"]["output_mode"],
            pca_components=CONFIG["dataset"]["PCA_components"],
            binary_labels=CONFIG["dataset"]["binary_labels"],
        )
        ablation_df.to_csv(ablation_path, index=False)

        plot_sweep_boxplot(
            ablation_df,
            save_path=sweep_path,
            y_label="Absolute error |W²/2 - Disagreement|",
        )
        plot_labels_sweep_violations(
            ablation_df,
            save_path=violations_path,
        )
    else:
        raise ValueError(f"Unsupported output_mode: {CONFIG['soga']['output_mode']}")




if __name__ == "__main__":
    main()