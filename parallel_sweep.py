from configs.config import CONFIG
from datasets.loaders import load_dataset
from experiments.training import train_mlp_classifier
from experiments.population import generate_population_from_config
from experiments.pairwise_logits import add_mc_logits
from utils.mlp_params import get_input_output_dim_from_mlp
from utils.mlp_forward import mlp_logits
from experiments.pairwise_surrogate import (
    run_surrogate_joint_gm_vs_rmse,
)
from experiments.pairwise_hard_labels import (
    run_surrogate_hard_labels_vs_disagreement,
    summarize_bound_violations,
)
from plots.plot_utils import     print_summary_and_correlations

from plots.plotting import (
                                            plot_sweep_boxplot,
                                            plot_labels_sweep_violations,)
from utils.gm_utils import fit_gaussian_mixture_from_labels
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits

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

parser.add_argument(
    "--workers",
    type=int,
    default=None,
    help=(
        "Number of processes for the hard-label ablation sweep. "
        "Default: up to 96 processes, capped by CPU affinity and the number of ablations."
    ),
)

parser.add_argument(
    "--threads",
    type=int,
    default=19,
    help=(
        "Number of processes for the hard-label ablation sweep. "
        "Default: up to 96 processes, capped by CPU affinity and the number of ablations."
    ),
)
args = parser.parse_args()
limit_thread=args.threads
CONFIG["dataset"]["dataset"] = args.dataset
CONFIG["dataset"]["random_state"] = args.seed

if args.output_mode == "logits" or args.output_mode == "hard_labels":
    CONFIG["soga"]["output_mode"] = args.output_mode
else :
    raise ValueError(f"Unsupported output_mode: {args.output_mode}. Must be 'logits' or 'hard_labels'.")

if CONFIG["dataset"]["dataset"] == "mnist" and  CONFIG['dataset']['binary_labels']:
    CONFIG["model"]["hidden_layer_sizes"]=(30,10)
        


_HARD_LABEL_CONTEXT = None


def _set_hard_label_context(
    population,
    input_gm,
    X_test,
    max_pairs,
    random_seed,
    error_tolerance,
    cov_threshold,
    binary_labels,
):
    global _HARD_LABEL_CONTEXT
    _HARD_LABEL_CONTEXT = {
        "population": population,
        "input_gm": input_gm,
        "X_test": X_test,
        "max_pairs": max_pairs,
        "random_seed": random_seed,
        "error_tolerance": error_tolerance,
        "cov_threshold": cov_threshold,
        "binary_labels": binary_labels,
    }


def _run_hard_label_ablation(n_components):
    """Run one independent hard-label ablation in a worker process."""
    context = _HARD_LABEL_CONTEXT
    if context is None:
        raise RuntimeError("Hard-label worker context was not initialized.")

    with threadpool_limits(limits=limit_thread):
        results, _ = run_surrogate_hard_labels_vs_disagreement(
            population=context["population"],
            n_pruned_soga=n_components,
            input_gm=context["input_gm"],
            max_pairs=context["max_pairs"],
            random_seed=context["random_seed"],
            error_tolerance=context["error_tolerance"],
            cov_threshold=context["cov_threshold"],
            n_components_tournament=n_components,
            binary_labels=context["binary_labels"],
            X_test=context["X_test"],
        )

    return n_components, results


def _hard_label_record(n_components, results, population):
    """Compute the same statistics as the original serial loop."""
    bound_violation_summary = summarize_bound_violations(results)

    print(f"\n=== hard-label ablation: n_components={n_components} ===")
    print_summary_and_correlations(
        results,
        ["dist", "disagreement", "test_disagreement"],
        population=population,
    )

    results_df = pd.DataFrame(results)
    disagreement = results_df["disagreement"].to_numpy(dtype=float)
    dist = results_df["dist"].to_numpy(dtype=float)
    abs_errors = np.abs(disagreement - dist)

    avg_error = float(np.mean(abs_errors))
    std_error = float(np.std(abs_errors, ddof=1))
    pearson = float(pearsonr(disagreement, dist).statistic)

    q1 = float(np.quantile(abs_errors, 0.25))
    median = float(np.quantile(abs_errors, 0.50))
    q3 = float(np.quantile(abs_errors, 0.75))
    iqr = q3 - q1

    lower_whisker = float(
        np.min(abs_errors[abs_errors >= q1 - 1.5 * iqr])
    )
    upper_whisker = float(
        np.max(abs_errors[abs_errors <= q3 + 1.5 * iqr])
    )

    return {
        "n_components": n_components,
        "avg_abs_error": avg_error,
        "std_abs_error": std_error,
        "pearson": pearson,
        "q1": q1,
        "median": median,
        "q3": q3,
        "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker,
        "% of violations": float(
            bound_violation_summary["% of violations"].iloc[0]
        ),
        "avg violation when violated": float(
            bound_violation_summary["avg violation when violated"].iloc[0]
        ),
        "max violation": float(
            bound_violation_summary["max violation"].iloc[0]
        ),
        "% avg violation": float(
            bound_violation_summary["% avg violation"].iloc[0]
        ),
        "max % violation": float(
            bound_violation_summary["max % violation"].iloc[0]
        ),
    }


def _available_cpus():
    """Respect CPU affinity when the process is restricted by a scheduler."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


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





    n_ablations=CONFIG["sensitivity"]["n_ablations_soga"]
    max_components=CONFIG["sensitivity"]["max_n_sensitivity_tests"]
    ablation_values = np.linspace(1, max_components, n_ablations, dtype=int).tolist()

    if CONFIG["soga"]["output_mode"] == "logits":
        for item in population:
            # Compute the test logits for each MLP in the population using the mlp_logits function
            item["test_logits"] = mlp_logits(item["mlp"], data["X_test"])

        results_dir = Path(__file__).resolve().parent / "results"/ "ablations"/"logits"
        results_dir.mkdir(parents=True, exist_ok=True)

        ablation_records = []
        for n_components in ablation_values:
            # Run the experiment: for each pair of models, produce SOGA approximation and compute RMSE between each pair of models
            results,transport_summary = run_surrogate_joint_gm_vs_rmse(
                population=population,
                input_dim=input_dim,
                output_dim=output_dim,
                n_pruned_soga=n_components,
                max_pairs=CONFIG["pairwise"]["max_pairs"],
                random_seed=CONFIG["pairwise"]["random_seed"],
                input_gm=input_gm,
                error_tolerance=CONFIG["soga"].get("error_tolerance", 1e-4),
                X_test=data["X_test"],
            )
            # print some summary statistics and correlations between the metrics of interest
            results_df = pd.DataFrame(results)
            rmse = results_df["test_rmse"].to_numpy(dtype=float)
            dist = results_df["dist"].to_numpy(dtype=float)
            abs_errors = np.abs(rmse - dist)
            avg_error = float(np.mean(abs_errors))
            std_error = float(np.std(abs_errors, ddof=1))
            pearson =float(pearsonr(rmse, dist).statistic)
            q1 = float(np.quantile(abs_errors, 0.25))
            median = float(np.quantile(abs_errors, 0.50))
            q3 = float(np.quantile(abs_errors, 0.75))

            iqr = q3 - q1

            lower_whisker = float(
                np.min(abs_errors[abs_errors >= q1 - 1.5 * iqr])
            )

            upper_whisker = float(
                np.max(abs_errors[abs_errors <= q3 + 1.5 * iqr])
            )

            ablation_records.append({
                "n_components": n_components,
                "avg_abs_error": avg_error,
                "std_abs_error": std_error,
                "q1": q1,
                "median": median,
                "q3": q3,
                "lower_whisker": lower_whisker,
                "upper_whisker": upper_whisker,
                "pearson": pearson,
            })

        ablation_df = pd.DataFrame(ablation_records)
        # set the correct path for the ablation results based on the dataset and output mode
        if CONFIG['dataset']["PCA_components"] is not None: 
            ablation_path = results_dir / f"{CONFIG['dataset']['dataset']}_{CONFIG['soga']['output_mode']}_PCA_{CONFIG['dataset']['PCA_components']}_ablations.csv"
        elif CONFIG['dataset']["binary_labels"]:
            ablation_path = results_dir / f"{CONFIG['dataset']['dataset']}_{CONFIG['soga']['output_mode']}_binary_ablations.csv"
        else:
            ablation_path = results_dir / f"{CONFIG['dataset']['dataset']}_{CONFIG['soga']['output_mode']}_ablations.csv"
        ablation_df.to_csv(ablation_path, index=False)





    # ------------------------------------------------------------------------
    #---------------------------LABELS experiments------------------------------------
    #------------------------------------------------------------------------





    elif CONFIG["soga"]["output_mode"] == "hard_labels":
        results_dir = (
            Path(__file__).resolve().parent
            / "results"
            / "ablations"
            / "labels"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        if not ablation_values:
            raise ValueError("The hard-label ablation sweep is empty.")

        available_cpus = _available_cpus()
        requested_workers = args.workers

        if requested_workers is not None and requested_workers < 1:
            raise ValueError("--workers must be at least 1.")

        
        worker_limit = requested_workers if requested_workers is not None else 96
        max_workers = min(
            worker_limit,
            available_cpus,
            len(ablation_values),
        )

        print(
            f"Running {len(ablation_values)} hard-label ablations with "
            f"{max_workers} worker process(es)."
        )

        _set_hard_label_context(
            population=population,
            input_gm=input_gm,
            X_test=data["X_test"],
            max_pairs=CONFIG["pairwise"]["max_pairs"],
            random_seed=CONFIG["pairwise"]["random_seed"],
            error_tolerance=CONFIG["soga"]["error_tolerance"],
            cov_threshold=CONFIG["soga"].get("cov_threshold", 1e-3),
            binary_labels=CONFIG["dataset"].get("binary_labels", False),
        )

        mp_context = mp.get_context("fork")

        records_by_index = {}
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_context,
        ) as executor:
            future_to_task = {
                executor.submit(_run_hard_label_ablation, n_components):
                (task_index, n_components)
                for task_index, n_components in enumerate(ablation_values)
            }

            for future in as_completed(future_to_task):
                task_index, n_components = future_to_task[future]
                try:
                    returned_components, results = future.result()
                except Exception as exc:
                    # Cancels tasks that have not started and reports which
                    # ablation failed instead of silently producing partial CSVs.
                    for pending in future_to_task:
                        pending.cancel()
                    raise RuntimeError(
                        "Hard-label ablation failed for "
                        f"n_components={n_components}"
                    ) from exc

                records_by_index[task_index] = _hard_label_record(
                    returned_components,
                    results,
                    population,
                )
                print(
                    "Completed hard-label ablation "
                    f"{len(records_by_index)}/{len(ablation_values)}: "
                    f"n_components={returned_components}"
                )

        # Preserve the original ablation order even though workers finish out of order.
        ablation_records = [
            records_by_index[task_index]
            for task_index in range(len(ablation_values))
        ]
        ablation_df = pd.DataFrame(ablation_records)

        if CONFIG["dataset"]["PCA_components"] is not None:
            ablation_path = results_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_"
                f"PCA_{CONFIG['dataset']['PCA_components']}_ablations.csv"
            )
        elif CONFIG["dataset"]["binary_labels"]:
            ablation_path = results_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_binary_ablations.csv"
            )
        else:
            ablation_path = results_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_ablations.csv"
            )

        ablation_df.to_csv(ablation_path, index=False)

        plots_dir = results_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        if CONFIG["dataset"]["PCA_components"] is not None:
            sweep_path = plots_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_"
                f"PCA_{CONFIG['dataset']['PCA_components']}_sweep.png"
            )
        elif CONFIG["dataset"]["binary_labels"]:
            sweep_path = plots_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_sweep.png"
            )
        else:
            sweep_path = plots_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_sweep.png"
            )

        plot_sweep_boxplot(
            ablation_df,
            save_path=sweep_path,
            y_label="Absolute error |W²/2 - Disagreement|",
        )
        if CONFIG["dataset"]["PCA_components"] is not None:
            violations_path = plots_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_"
                f"PCA_{CONFIG['dataset']['PCA_components']}_violations.png"
            )
        elif CONFIG["dataset"]["binary_labels"]:
            violations_path = plots_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_violations.png"
            )
        else:
            violations_path = plots_dir / (
                f"{CONFIG['dataset']['dataset']}_"
                f"{CONFIG['soga']['output_mode']}_violations.png"
            )
        plot_labels_sweep_violations(
            ablation_df,
            save_path=violations_path,
        )
    else:
        raise ValueError(f"Unsupported output_mode: {CONFIG['soga']['output_mode']}")




if __name__ == "__main__":
    main()