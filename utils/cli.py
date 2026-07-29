import argparse

from configs.config import CONFIG
import ast

def apply_cli_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default=CONFIG["dataset"]["dataset"],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=CONFIG["model"]["random_state"],
    )

    parser.add_argument(
        "--output_mode",
        type=str,
        choices=("logits", "hard_labels", "regression"),
        default=CONFIG["soga"]["output_mode"],
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default=CONFIG["model"]["hidden_layer_sizes"],
    )
    
    parser.add_argument(
        "--components",
        type=int,
        default=CONFIG["soga"]["n_pruned_soga"],
    )
    parser.add_argument(
        "--pca",
        type=int,
        default=CONFIG["dataset"]["PCA_components"],
    )
    parser.add_argument(
        "--binary",
        type=bool,
        default=CONFIG["dataset"]["binary_labels"],
    )
    args = parser.parse_args()

    CONFIG["dataset"]["dataset"] = args.dataset
    CONFIG["model"]["random_state"] = args.seed
    CONFIG["soga"]["output_mode"] = args.output_mode
    CONFIG["model"]["hidden_layer_sizes"] = ast.literal_eval(args.architecture)
    CONFIG["soga"]["n_pruned_soga"] = args.components
    CONFIG["dataset"]["PCA_components"]= args.pca
    CONFIG["dataset"]["binary_labels"] = args.binary

    if CONFIG["dataset"]["binary_labels"]:
        CONFIG["model"]["hidden_layer_sizes"] = (30, 10)