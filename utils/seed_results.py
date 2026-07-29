from pathlib import Path

import pandas as pd

from plots.plot_utils import (
    _pairwise_summary_row,
    _three_way_pairwise_summary_row,
    _transport_summary_row,
)


def get_results_dir(dataset, output_mode, *, binary_labels=False, pca_components=None):
    root_dir = Path(__file__).resolve().parent.parent

    if output_mode == "logits":
        subdir = "logits"
    elif output_mode == "hard_labels":
        subdir = "labels"
    elif output_mode == "regression":
        subdir = "regression"
    else:
        raise ValueError(f"Unsupported output_mode: {output_mode}")

    if binary_labels:
        dataset_name = f"{dataset}_binary"
    elif pca_components is not None:
        dataset_name = f"{dataset}_PCA_{pca_components}"
    else:
        dataset_name = dataset

    results_dir = root_dir / "results" / subdir / dataset_name
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def save_results_csv(results_dir, filename, results):
    results_path = results_dir / filename
    results.to_csv(results_path, index=False)
    return results_path


def build_logits_summary_row(results, transport_summary):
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
    return summary_row


def build_hard_labels_summary_row(
    results,
    transport_summary,
    bound_violation_summary,
    violation_gaps_summary,
):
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
    summary_row.update(
        {
            "bound_violations_pct_of_violations": float(bound_summary["% of violations"]),
            "bound_violations_pct_of_violations_is_diag": float(bound_summary["% of violations is_diag"]),
            "bound_violations_avg_violation_when_violated": float(bound_summary["avg violation when violated"]),
            "bound_violations_max_violation": float(bound_summary["max violation"]),
            "bound_violations_pct_avg_violation": float(bound_summary["% avg violation"]),
            "bound_violations_max_pct_violation": float(bound_summary["max % violation"]),
        }
    )
    summary_row.update(
        {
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
        }
    )
    return summary_row


def save_summary_csv(results_dir, seed, output_mode, summary_row):
    summary_df = pd.DataFrame([summary_row])
    summary_path = results_dir / f"SEED_{seed}_{output_mode}_summary.csv"
    summary_df.to_csv(summary_path, index=False, float_format="%.6g")
    return summary_path



def flatten_summary_df(summary_df, prefix="bound"):
    """
    Convert a one-row summary DataFrame into a flat dictionary
    with clean CSV-friendly column names.
    """
    if summary_df.empty:
        return {}

    row = summary_df.iloc[0].to_dict()

    def clean_key(k):
        k = str(k)
        k = k.replace("%", "pct")
        k = k.replace(" ", "_")
        k = k.replace("/", "_")
        k = k.replace("-", "_")
        k = k.lower()
        return f"{prefix}_{k}"

    return {clean_key(k): v for k, v in row.items()}