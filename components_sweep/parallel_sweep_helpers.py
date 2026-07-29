import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from threadpoolctl import threadpool_limits

from configs.config import CONFIG
from experiments.pairwise_hard_labels import (
    run_surrogate_hard_labels_vs_disagreement,
    summarize_bound_violations,
)
from experiments.pairwise_surrogate import run_surrogate_joint_gm_vs_rmse
from plots.plot_utils import print_summary_and_correlations


_HARD_LABEL_CONTEXT = None
_LOGITS_CONTEXT = None
_THREAD_LIMIT = 19


def build_parser():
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
    return parser


def parse_args():
    return build_parser().parse_args()


def apply_args_to_config(args):
    CONFIG["dataset"]["dataset"] = args.dataset
    CONFIG["dataset"]["random_state"] = args.seed

    if args.output_mode in {"logits", "hard_labels"}:
        CONFIG["soga"]["output_mode"] = args.output_mode
    else:
        raise ValueError(
            f"Unsupported output_mode: {args.output_mode}. Must be 'logits' or 'hard_labels'."
        )

    if CONFIG["dataset"]["dataset"] == "mnist" and CONFIG["dataset"]["binary_labels"]:
        CONFIG["model"]["hidden_layer_sizes"] = (30, 10)


def set_thread_limit(limit_thread):
    global _THREAD_LIMIT
    _THREAD_LIMIT = limit_thread


def set_hard_label_context(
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


def set_logits_context(
    population,
    input_dim,
    output_dim,
    input_gm,
    X_test,
    max_pairs,
    random_seed,
    error_tolerance,
):
    global _LOGITS_CONTEXT
    _LOGITS_CONTEXT = {
        "population": population,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "input_gm": input_gm,
        "X_test": X_test,
        "max_pairs": max_pairs,
        "random_seed": random_seed,
        "error_tolerance": error_tolerance,
    }


def _run_hard_label_ablation(n_components):
    context = _HARD_LABEL_CONTEXT
    if context is None:
        raise RuntimeError("Hard-label worker context was not initialized.")

    with threadpool_limits(limits=_THREAD_LIMIT):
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


def _run_logits_ablation(n_components):
    context = _LOGITS_CONTEXT
    if context is None:
        raise RuntimeError("Logits worker context was not initialized.")

    with threadpool_limits(limits=_THREAD_LIMIT):
        results, transport_summary = run_surrogate_joint_gm_vs_rmse(
            population=context["population"],
            input_dim=context["input_dim"],
            output_dim=context["output_dim"],
            n_pruned_soga=n_components,
            max_pairs=context["max_pairs"],
            random_seed=context["random_seed"],
            input_gm=context["input_gm"],
            error_tolerance=context["error_tolerance"],
            X_test=context["X_test"],
        )

    return n_components, results, transport_summary


def _logits_record(n_components, results):
    results_df = pd.DataFrame(results)
    rmse = results_df["test_rmse"].to_numpy(dtype=float)
    dist = results_df["dist"].to_numpy(dtype=float)
    abs_errors = np.abs(rmse - dist)

    q1 = float(np.quantile(abs_errors, 0.25))
    q3 = float(np.quantile(abs_errors, 0.75))
    iqr = q3 - q1

    return {
        "n_components": n_components,
        "avg_abs_error": float(np.mean(abs_errors)),
        "std_abs_error": float(np.std(abs_errors, ddof=1)),
        "q1": q1,
        "median": float(np.quantile(abs_errors, 0.50)),
        "q3": q3,
        "lower_whisker": float(np.min(abs_errors[abs_errors >= q1 - 1.5 * iqr])),
        "upper_whisker": float(np.max(abs_errors[abs_errors <= q3 + 1.5 * iqr])),
        "pearson": float(pearsonr(rmse, dist).statistic),
    }


def _hard_label_record(n_components, results, population):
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

    q1 = float(np.quantile(abs_errors, 0.25))
    q3 = float(np.quantile(abs_errors, 0.75))
    iqr = q3 - q1

    return {
        "n_components": n_components,
        "avg_abs_error": float(np.mean(abs_errors)),
        "std_abs_error": float(np.std(abs_errors, ddof=1)),
        "pearson": float(pearsonr(disagreement, dist).statistic),
        "q1": q1,
        "median": float(np.quantile(abs_errors, 0.50)),
        "q3": q3,
        "lower_whisker": float(np.min(abs_errors[abs_errors >= q1 - 1.5 * iqr])),
        "upper_whisker": float(np.max(abs_errors[abs_errors <= q3 + 1.5 * iqr])),
        "% of violations": float(bound_violation_summary["% of violations"].iloc[0]),
        "avg violation when violated": float(
            bound_violation_summary["avg violation when violated"].iloc[0]
        ),
        "max violation": float(bound_violation_summary["max violation"].iloc[0]),
        "% avg violation": float(bound_violation_summary["% avg violation"].iloc[0]),
        "max % violation": float(bound_violation_summary["max % violation"].iloc[0]),
    }


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def build_results_dir(base_dir, output_mode):
    return base_dir / "results" / "ablations" / output_mode


def build_ablation_paths(
    results_dir,
    dataset,
    output_mode,
    pca_components=None,
    binary_labels=False,
):
    if pca_components is not None:
        ablation_path = results_dir / f"{dataset}_{output_mode}_PCA_{pca_components}_ablations.csv"
    elif binary_labels:
        ablation_path = results_dir / f"{dataset}_{output_mode}_binary_ablations.csv"
    else:
        ablation_path = results_dir / f"{dataset}_{output_mode}_ablations.csv"

    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if pca_components is not None:
        sweep_path = plots_dir / f"{dataset}_{output_mode}_PCA_{pca_components}_sweep.png"
        violations_path = plots_dir / f"{dataset}_{output_mode}_PCA_{pca_components}_violations.png"
    else:
        sweep_path = plots_dir / f"{dataset}_{output_mode}_sweep.png"
        violations_path = plots_dir / f"{dataset}_{output_mode}_violations.png"

    return ablation_path, plots_dir, sweep_path, violations_path


def run_logits_ablations(
    population,
    input_dim,
    output_dim,
    input_gm,
    X_test,
    ablation_values,
    max_pairs,
    random_seed,
    error_tolerance,
    workers,
):
    if workers is not None and workers < 1:
        raise ValueError("--workers must be at least 1.")

    worker_limit = workers if workers is not None else 96
    max_workers = min(worker_limit, available_cpus(), len(ablation_values))

    print(
        f"Running {len(ablation_values)} logits ablations with "
        f"{max_workers} worker process(es)."
    )

    set_logits_context(
        population=population,
        input_dim=input_dim,
        output_dim=output_dim,
        input_gm=input_gm,
        X_test=X_test,
        max_pairs=max_pairs,
        random_seed=random_seed,
        error_tolerance=error_tolerance,
    )

    mp_context = mp.get_context("fork")
    records_by_index = {}

    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
        future_to_task = {
            executor.submit(_run_logits_ablation, n_components): (task_index, n_components)
            for task_index, n_components in enumerate(ablation_values)
        }

        for future in as_completed(future_to_task):
            task_index, n_components = future_to_task[future]
            try:
                returned_components, results, _ = future.result()
            except Exception as exc:
                for pending in future_to_task:
                    pending.cancel()
                raise RuntimeError(
                    "Logits ablation failed for " f"n_components={n_components}"
                ) from exc

            records_by_index[task_index] = _logits_record(returned_components, results)
            print(
                "Completed logits ablation "
                f"{len(records_by_index)}/{len(ablation_values)}: "
                f"n_components={returned_components}"
            )

    return [records_by_index[task_index] for task_index in range(len(ablation_values))]


def run_hard_label_ablations(
    population,
    input_gm,
    X_test,
    ablation_values,
    max_pairs,
    random_seed,
    error_tolerance,
    cov_threshold,
    binary_labels,
    workers,
):
    if not ablation_values:
        raise ValueError("The hard-label ablation sweep is empty.")

    if workers is not None and workers < 1:
        raise ValueError("--workers must be at least 1.")

    worker_limit = workers if workers is not None else 96
    max_workers = min(worker_limit, available_cpus(), len(ablation_values))

    print(
        f"Running {len(ablation_values)} hard-label ablations with "
        f"{max_workers} worker process(es)."
    )

    set_hard_label_context(
        population=population,
        input_gm=input_gm,
        X_test=X_test,
        max_pairs=max_pairs,
        random_seed=random_seed,
        error_tolerance=error_tolerance,
        cov_threshold=cov_threshold,
        binary_labels=binary_labels,
    )

    mp_context = mp.get_context("fork")
    records_by_index = {}

    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
        future_to_task = {
            executor.submit(_run_hard_label_ablation, n_components): (task_index, n_components)
            for task_index, n_components in enumerate(ablation_values)
        }

        for future in as_completed(future_to_task):
            task_index, n_components = future_to_task[future]
            try:
                returned_components, results = future.result()
            except Exception as exc:
                for pending in future_to_task:
                    pending.cancel()
                raise RuntimeError(
                    "Hard-label ablation failed for " f"n_components={n_components}"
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

    return [records_by_index[task_index] for task_index in range(len(ablation_values))]