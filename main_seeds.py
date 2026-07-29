from configs.config import CONFIG
from datasets.loaders import load_dataset
from experiments.training import train_mlp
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
    summarize_bound_violations_regression,
)
from plots.plot_utils import (
    print_summary_and_correlations,
)
from plots.plotting import (plot_surrogate_joint_gm_vs_mee,
                                            plot_surrogate_hard_labels_vs_disagreement,
                                            plot_surrogate_hard_labels_vs_accuracy_diff,
                                            plot_logits_resolution_sweep_boxplot,
                                            plot_logits_resolution_sweep_summary,
                                            plot_hard_labels_resolution_sweep_summary,
                                            plot_hard_labels_resolution_sweep_boxplot)
from plots.pair_diagnostics import create_logits_pair_diagnostics
from utils.gm_utils import prepare_input_gm
from utils.seed_results import (
    build_hard_labels_summary_row,
    build_logits_summary_row,
    get_results_dir,
    save_results_csv,
    save_summary_csv,
    flatten_summary_df,
)

from utils.cli import apply_cli_arguments
from plots.non_diagonal_pairs import create_non_diagonal_pair_diagnostics


def main():
    apply_cli_arguments() #main arguments can be passed via command line to override the default values in CONFIG
    results_dir = get_results_dir(
            CONFIG["dataset"]["dataset"],
            CONFIG["soga"]["output_mode"],
            binary_labels=CONFIG["dataset"]["binary_labels"],
            pca_components=CONFIG["dataset"]["PCA_components"],
    )

    #dataset loading and MLP training
    data = load_dataset(**CONFIG["dataset"])
    mlp = train_mlp(
        X_train=data["X_train"],
        y_train=data["y_train"],
        model_config=CONFIG["model"],
        output_mode=CONFIG["soga"]["output_mode"],
    )


    # you need to evaluate y_pred
    input_dim, output_dim = get_input_output_dim_from_mlp(mlp)

    #create a population of MLPs from the base MLP 
    population = generate_population_from_config(
        base_mlp=mlp,
        population_config=CONFIG["population"],
        output_mode=CONFIG["soga"]["output_mode"],
        X_eval=data["X_test"],
        y_eval=data["y_test"],
    )

    # Fit and regularize the input Gaussian mixture if enabled in the configuration
    input_gm = prepare_input_gm(
    data=data,
    soga_config=CONFIG["soga"],
    output_mode=CONFIG['soga']['output_mode'],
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




    if CONFIG["soga"]["output_mode"] == "logits" or CONFIG["soga"]["output_mode"] == "regression":
        for item in population:
            # Compute the test logits for each MLP in the population using the mlp_logits function, it is equivalent for regression outputs, since the last layer is linear and no activation is applied.
            item["test_logits"] = mlp_logits(item["mlp"], data["X_test"])

        #if output mode is regression,
        # store the prediction
        #  compute mee of each model in the population, (this should be done before ramification)
        #  then for each pair compute |delta_mee|
        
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
            if CONFIG["soga"]["output_mode"]=='logits':
                create_logits_pair_diagnostics(results, population, data, input_gm, CONFIG, results_dir)

                if CONFIG["output"]["print_latex_summaries"]:
                    summary_row = build_logits_summary_row(results, transport_summary)
                    save_summary_csv(
                        results_dir,
                        CONFIG["model"]["random_state"],
                        CONFIG["soga"]["output_mode"],
                        summary_row,
                    )

            else:
                # regression output mode
                create_non_diagonal_pair_diagnostics(
                    results, population, input_dim, output_dim, input_gm, CONFIG
                )
                bound_violation_summary = summarize_bound_violations_regression(results)
                print("Bound violation summary for regression:")
                print(bound_violation_summary)
                if CONFIG["output"]["print_latex_summaries"]:

                    summary_row = build_logits_summary_row(results, transport_summary)

                    # Add regression bound violation diagnostics to the summary CSV
                    violation_row = flatten_summary_df(
                        bound_violation_summary,
                        prefix="bound",
                    )

                    summary_row.update(violation_row)

                    save_summary_csv(
                        results_dir,
                        CONFIG["model"]["random_state"],
                        CONFIG["soga"]["output_mode"],
                        summary_row,
                    )


                print(results[["paired_soga_rms", "rmse", "test_rmse", "dist"]].corr())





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

            results_path = save_results_csv(
                results_dir,
                "logits_resolution_sweep.csv",
                results,
            )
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

            summary_row = build_hard_labels_summary_row(
                results,
                transport_summary,
                bound_violation_summary,
                violation_gaps_summary,
            )
            summary_path = save_summary_csv(
                results_dir,
                CONFIG["model"]["random_state"],
                CONFIG["soga"]["output_mode"],
                summary_row,
            )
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

            results_path = save_results_csv(
                results_dir,
                "hard_labels_resolution_sweep.csv",
                results,
            )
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
