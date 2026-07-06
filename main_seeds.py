from configs.config import CONFIG
from datasets.loaders import load_dataset
from experiments.training import train_mlp_classifier
from experiments.population import generate_population_from_config
from experiments.pairwise_logits import add_mc_logits
from utils.mlp_params import get_input_output_dim_from_mlp
from utils.mlp_forward import mlp_logits
from experiments.pairwise_surrogate import (
    run_logits_resolution_sweep_vs_mee,
    run_surrogate_joint_gm_vs_rmse,
)
from experiments.pairwise_hard_labels import (
    run_surrogate_hard_labels_vs_disagreement,
    run_hard_labels_resolution_sweep_vs_disagreement,
    summarize_bound_violations,
    summarize_violation_gaps,
)
from plots.plot_utils import (
    print_summary_and_correlations,
    _transport_summary_row,
    _three_way_pairwise_summary_row,
    _pairwise_summary_row,
)
from plots.plotting import (plot_surrogate_joint_gm_vs_mee,
                                            plot_surrogate_hard_labels_vs_disagreement,
                                            plot_surrogate_hard_labels_vs_accuracy_diff,
                                            plot_logits_resolution_sweep_boxplot,
                                            plot_logits_resolution_sweep_summary,
                                            plot_hard_labels_resolution_sweep_summary,
                                            plot_hard_labels_resolution_sweep_boxplot)
from utils.gm_utils import fit_gaussian_mixture_from_labels
import numpy as np
import pandas as pd
from pathlib import Path

import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    type=str,
    default=CONFIG["dataset"]["dataset"],
)

parser.add_argument(
    "--seed",
    type=int,
    default=CONFIG["dataset"]["random_state"],
)
parser.add_argument(
    "--output_mode",
    type=str,
    default=CONFIG["soga"]["output_mode"],
)


args = parser.parse_args()

CONFIG["dataset"]["dataset"] = args.dataset
CONFIG["model"]["random_state"] = args.seed

if args.output_mode == "logits" or args.output_mode == "hard_labels":
    CONFIG["soga"]["output_mode"] = args.output_mode
else :
    raise ValueError(f"Unsupported output_mode: {args.output_mode}. Must be 'logits' or 'hard_labels'.")

if CONFIG['dataset']['binary_labels']:
    CONFIG["model"]["hidden_layer_sizes"]=(30,10)
        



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
        X_eval=data["X_test"],
        y_eval=data["y_test"],
    )

    # Fit once on the training set and reuse the same GM for both MC and SOGA.
    gm_flag = CONFIG["soga"].get("gm_n_components", None)

    # If CONFIG['soga']['gm_n_components'] is True, use a per-label GM.
    # If it is None, do not provide an input GM (input_gm = None).
    if gm_flag is True:
        # input_gm is exactly the tuple returned by fit_gaussian_mixture_from_labels
        input_gm = fit_gaussian_mixture_from_labels(
            data["X_train"], data["y_train"]
        )
        pis, mus, Sigmas = input_gm
        print(f"Fitted input GM with per-label ({pis.shape[0]} components)")
    else:
        input_gm = None
        print("Input GM disabled (CONFIG['soga']['gm_n_components'] is None)")

    # If an input GM was produced, ensure numerical stability
    if input_gm is not None:
        pis, mus, Sigmas = input_gm
        Sigmas = 0.5 * (Sigmas + np.swapaxes(Sigmas, -1, -2))
        d = Sigmas.shape[-1]
        traces = np.trace(Sigmas, axis1=-2, axis2=-1)
        eps = np.maximum(1e-10, 1e-8 * traces / d)
        Sigmas += eps[:, None, None] * np.eye(d)
        # update input_gm tuple with regularized Sigmas
        input_gm = (pis, mus, Sigmas)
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




    if CONFIG["soga"]["output_mode"] == "logits":
        for item in population:
            # Compute the test logits for each MLP in the population using the mlp_logits function
            item["test_logits"] = mlp_logits(item["mlp"], data["X_test"])

        results_dir = Path(__file__).resolve().parent / "results"/ "logits"/ f"{CONFIG['dataset']['dataset']}"
        results_dir.mkdir(parents=True, exist_ok=True)

        sweep_iterations = CONFIG["soga"].get("n_pruned_soga_sweep_iterations")

        if sweep_iterations is None:
            # Run the experiment: for each pair of models, produce SOGA approximation and compute RMSE between each pair of models
            results,transport_summary = run_surrogate_joint_gm_vs_rmse(
                population=population,
                input_dim=input_dim,
                output_dim=output_dim,
                n_pruned_soga=CONFIG["soga"]["n_pruned_soga"],
                max_pairs=CONFIG["pairwise"]["max_pairs"],
                random_seed=CONFIG["pairwise"]["random_seed"],
                input_gm=input_gm,
                error_tolerance=CONFIG["soga"].get("error_tolerance", 1e-4),
                X_test=data["X_test"],
            )
            # print some summary statistics and correlations between the metrics of interest
            print_summary_and_correlations(results, ["dist", "rmse", "test_rmse"])

            plot_surrogate_joint_gm_vs_mee(
                results)
            if CONFIG["output"]["print_latex_summaries"]:
                summary_row = {}
                summary_row.update(
                    _pairwise_summary_row(
                        results,
                        "dist",
                        "test_rmse",
                        "dist_test_rmse",
                    )
                )
                summary_row.update(
                    _transport_summary_row(
                        transport_summary,
                        "transport",
                    )
                )
                summary_row.update(
                    _three_way_pairwise_summary_row(
                        results,
                        ["dist", "rmse", "test_rmse"],
                        "three_way",
                    )
                )
                summary_row.update(
                    _pairwise_summary_row(
                        results,
                        "dist",
                        "empirical_w2",
                        "dist_empirical_w2",
                    )
                )

                summary_df = pd.DataFrame([summary_row])
                summary_path = results_dir / f"SEED_{CONFIG['model']['random_state']}_logits_summary.csv"
                summary_df.to_csv(summary_path, index=False, float_format="%.6g")
        else:
            # this runs a sweep over the number of SOGA components to see how the distributional summary is affected by the number of components in the SOGA approximation
            results = run_logits_resolution_sweep_vs_mee(
                population=population,
                input_dim=input_dim,
                output_dim=output_dim,
                n_pruned_soga=CONFIG["soga"]["n_pruned_soga"],
                n_pruned_soga_sweep_iterations=sweep_iterations,
                input_gm=input_gm,
                max_pairs=CONFIG["pairwise"]["max_pairs"],
                random_seed=CONFIG["pairwise"]["random_seed"],
                error_tolerance=CONFIG["soga"].get("error_tolerance", 1e-4),
            )

            results_path = results_dir / "logits_resolution_sweep.csv"
            results.to_csv(results_path, index=False)
            print(f"Saved logits resolution sweep to {results_path}")

            if CONFIG["output"]["show_plots"]:
                plot_logits_resolution_sweep_summary(
                    results,
                    save_path=results_dir / "logits_resolution_sweep_summary.png",
                )
                plot_logits_resolution_sweep_boxplot(
                    results,
                    save_path=results_dir / "logits_resolution_sweep_boxplot.png",
                )




    # ------------------------------------------------------------------------
    #---------------------------LABELS experiments------------------------------------
    #------------------------------------------------------------------------





    elif CONFIG["soga"]["output_mode"] == "hard_labels":
        # this runs the hard labels experiments, which are similar to the logits experiments but use hard labels instead of logits
        if CONFIG["dataset"]["binary_labels"]:
            results_dir = Path(__file__).resolve().parent / "results"/ "labels"/ f"{CONFIG['dataset']['dataset']}_binary"
        elif CONFIG["dataset"]["PCA_components"] is not None:
            results_dir = Path(__file__).resolve().parent / "results"/ "labels"/ f"{CONFIG['dataset']['dataset']}_PCA_{CONFIG['dataset']['PCA_components']}"
        else:
            results_dir = Path(__file__).resolve().parent / "results"/ "labels"/ f"{CONFIG['dataset']['dataset']}"
        results_dir.mkdir(parents=True, exist_ok=True)

        sweep_iterations_hl = CONFIG["soga"].get("n_pruned_soga_sweep_iterations")

        if sweep_iterations_hl is None:
            # similarly to logits, we run the experiment for each pair of models, produce SOGA approximation and compute disagreement between each pair of models
            results,transport_summary = run_surrogate_hard_labels_vs_disagreement(
                population=population,
                n_pruned_soga=CONFIG["soga"]["n_pruned_soga"],
                input_gm=input_gm,
                max_pairs=CONFIG["pairwise"]["max_pairs"],
                random_seed=CONFIG["pairwise"]["random_seed"],
                error_tolerance=CONFIG["soga"]["error_tolerance"],
                cov_threshold=CONFIG["soga"].get("cov_threshold", 1e-3),
                n_components_tournament=CONFIG["soga"].get("n_components_tournament", None),
                binary_labels=CONFIG["dataset"].get("binary_labels", False),
                X_test=data["X_test"],
            )

            bound_violation_summary = summarize_bound_violations(results)
            print_summary_and_correlations(
                results,
                ["dist", "disagreement", "test_disagreement"],
                population=population,
            )



            violation_gaps_summary=summarize_violation_gaps(results)

            summary_row = {}
            summary_row.update(
                _pairwise_summary_row(
                    results,
                    "dist",
                    "test_disagreement",
                    "dist_test_disagreement",
                )
            )
            summary_row.update(
                _transport_summary_row(
                    transport_summary,
                    "transport",
                )
            )
            summary_row.update(
                _three_way_pairwise_summary_row(
                    results,
                    ["dist", "disagreement", "test_disagreement"],
                    "three_way",
                )
            )
            summary_row.update(
                _pairwise_summary_row(
                    results,
                    "dist",
                    "empirical_w2",
                    "dist_empirical_w2",
                )
            )

            bound_summary = bound_violation_summary.iloc[0].to_dict()
            summary_row.update({
                "bound_violations_pct_of_violations": float(bound_summary["% of violations"]),
                "bound_violations_pct_of_violations_is_diag": float(bound_summary["% of violations is_diag"]),
                "bound_violations_avg_violation_when_violated": float(bound_summary["avg violation when violated"]),
                "bound_violations_max_violation": float(bound_summary["max violation"]),
                "bound_violations_pct_avg_violation": float(bound_summary["% avg violation"]),
                "bound_violations_max_pct_violation": float(bound_summary["max % violation"]),
            })
            summary_row.update({
                "violation_gaps_test_disagreement_minus_MC_disagreement_mean": float(
                    violation_gaps_summary.loc[
                        "test_disagreement - MC_disagreement", "mean"
                    ]
                ),
                "violation_gaps_test_disagreement_minus_SOGA_mean": float(
                    violation_gaps_summary.loc[
                        "test_disagreement - SOGA", "mean"
                    ]
                ),
                "violation_gaps_MC_disagreement_minus_SOGA_mean": float(
                    violation_gaps_summary.loc[
                        "MC_disagreement - SOGA", "mean"
                    ]
                ),

                # "violation_gaps_test_disagreement_minus_MC_disagreement_q1": float(
                #     violation_gaps_summary.loc[
                #         "test_disagreement - MC_disagreement", "q1"
                #     ]
                # ),
                # "violation_gaps_test_disagreement_minus_SOGA_q1": float(
                #     violation_gaps_summary.loc[
                #         "test_disagreement - SOGA", "q1"
                #     ]
                # ),
                # "violation_gaps_MC_disagreement_minus_SOGA_q1": float(
                #     violation_gaps_summary.loc[
                #         "MC_disagreement - SOGA", "q1"
                #     ]
                # ),

                "violation_gaps_test_disagreement_minus_MC_disagreement_median": float(
                    violation_gaps_summary.loc[
                        "test_disagreement - MC_disagreement", "median"
                    ]
                ),
                "violation_gaps_test_disagreement_minus_SOGA_median": float(
                    violation_gaps_summary.loc[
                        "test_disagreement - SOGA", "median"
                    ]
                ),
                "violation_gaps_MC_disagreement_minus_SOGA_median": float(
                    violation_gaps_summary.loc[
                        "MC_disagreement - SOGA", "median"
                    ]
                ),

                # "violation_gaps_test_disagreement_minus_MC_disagreement_q3": float(
                #     violation_gaps_summary.loc[
                #         "test_disagreement - MC_disagreement", "q3"
                #     ]
                # ),
                # "violation_gaps_test_disagreement_minus_SOGA_q3": float(
                #     violation_gaps_summary.loc[
                #         "test_disagreement - SOGA", "q3"
                #     ]
                # ),
                # "violation_gaps_MC_disagreement_minus_SOGA_q3": float(
                #     violation_gaps_summary.loc[
                #         "MC_disagreement - SOGA", "q3"
                #     ]
                # ),
            })
            summary_df = pd.DataFrame([summary_row])
            summary_path = results_dir / f"SEED_{CONFIG['model']['random_state']}_hard_labels_summary.csv"
            summary_df.to_csv(summary_path, index=False, float_format="%.6g")
            print("saved in ", summary_path)
            if CONFIG["output"]["show_plots"]:
                plot_surrogate_hard_labels_vs_disagreement(results)
                plot_surrogate_hard_labels_vs_accuracy_diff(results)
        else:
            #similarly to logits, we run a sweep over the number of SOGA components to see how the distributional summary is affected by the number of components in the SOGA approximation
            results = run_hard_labels_resolution_sweep_vs_disagreement(
                population=population,
                n_pruned_soga=CONFIG["soga"]["n_pruned_soga"],
                n_pruned_soga_sweep_iterations=sweep_iterations_hl,
                input_gm=input_gm,
                max_pairs=CONFIG["pairwise"]["max_pairs"],
                random_seed=CONFIG["pairwise"]["random_seed"],
                error_tolerance=CONFIG["soga"]["error_tolerance"],
                cov_threshold=CONFIG["soga"].get("cov_threshold", 1e-3),
                n_components_tournament= CONFIG["soga"]["n_pruned_soga"], # n components here is unused (!)
                binary_labels=CONFIG["dataset"].get("binary_labels", False),
            )

            results_path = results_dir / "hard_labels_resolution_sweep.csv"
            results.to_csv(results_path, index=False)
            print(f"Saved hard_labels resolution sweep to {results_path}")

            if CONFIG["output"]["show_plots"]:
                plot_hard_labels_resolution_sweep_summary(
                    results,
                    save_path=results_dir / "hard_labels_resolution_sweep_summary.png",
                )
                plot_hard_labels_resolution_sweep_boxplot(
                    results,
                    save_path=results_dir / "hard_labels_resolution_sweep_boxplot.png",
                )

    else:
        raise ValueError(f"Unsupported output_mode: {CONFIG['soga']['output_mode']}")




if __name__ == "__main__":
    main()