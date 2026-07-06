
from pathlib import Path

import pandas as pd


CSV_PATHS = [
    Path("results/labels/iris/aggregated_results.csv"),
    Path("results/labels/wine/aggregated_results.csv"),
    Path("results/labels/mnist_PCA_50/aggregated_results.csv"),
    Path("results/labels/mnist_binary/aggregated_results.csv"),
]
OUTPUT_DIR = Path("latex_tables")
DATASET_ORDER = [
    "wine",
    "iris",
    "mnist_PCA_50",
    "mnist_binary",
]
def load_results(paths):
    frames = []

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        if "dataset" not in df.columns:
            raise KeyError(f"'dataset' column missing in {path}")

        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    merged["dataset"] = pd.Categorical(
        merged["dataset"],
        categories=DATASET_ORDER,
        ordered=True,
    )

    return merged.sort_values("dataset").reset_index(drop=True)

def generate_three_way_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                latex_text(row["dataset"]),

                # MC - SOGA
                fmt_mean_std(
                    row,
                    "three_way_disagreement_dist_corr_mean",
                    "three_way_disagreement_dist_corr_std",
                ),
                fmt_mean_std(
                    row,
                    "three_way_disagreement_dist_avg_abs_error_mean",
                    "three_way_disagreement_dist_avg_abs_error_std",
                ),

                # MC - Test
                fmt_mean_std(
                    row,
                    "three_way_disagreement_test_disagreement_corr_mean",
                    "three_way_disagreement_test_disagreement_corr_std",
                ),
                fmt_mean_std(
                    row,
                    "three_way_disagreement_test_disagreement_avg_abs_error_mean",
                    "three_way_disagreement_test_disagreement_avg_abs_error_std",
                ),

                # SOGA - Test
                fmt_mean_std(
                    row,
                    "three_way_test_disagreement_dist_corr_mean",
                    "three_way_test_disagreement_dist_corr_std",
                ),
                fmt_mean_std(
                    row,
                    "three_way_test_disagreement_dist_avg_abs_error_mean",
                    "three_way_test_disagreement_dist_avg_abs_error_std",
                ),
            ]
        )

    save_table(
        "three_way_comparison.tex",
        [
            r"\begin{table*}[h]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"& \multicolumn{2}{c}{MC--SOGA} "
            r"& \multicolumn{2}{c}{MC--Test} "
            r"& \multicolumn{2}{c}{SOGA--Test} \\",
            r"\cmidrule(lr){2-3}"
            r"\cmidrule(lr){4-5}"
            r"\cmidrule(lr){6-7}",
            r"Dataset "
            r"& Corr. & Avg. error "
            r"& Corr. & Avg. error "
            r"& Corr. & Avg. error \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{"
            r"Pairwise comparison between Monte Carlo disagreement, "
            r"test-set disagreement, and the SOGA-based distance. "
            r"Entries report mean $\pm$ standard deviation across seeds."
            r"}",
            r"\label{tab:three_way_comparison}",
            r"\end{table*}",
        ],
    )
def fmt_mean_std(row, mean_col, std_col, *, percent=False, sign=1):
    mean = row[mean_col]
    std = row[std_col]

    if pd.isna(mean):
        return "--"

    mean *= sign
    suffix = r"\%" if percent else ""

    if pd.isna(std):
        return f"${mean:.3f}{suffix}$"

    return f"${mean:.3f} \\pm {std:.3f}{suffix}$"


def fmt_value(row, column, *, percent=False, sign=1):
    value = row[column]

    if pd.isna(value):
        return "--"

    value *= sign
    suffix = r"\%" if percent else ""

    return f"${value:.3f}{suffix}$"


def latex_text(value):
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
    )


def latex_rows(rows):
    return "\n".join(" & ".join(row) + r" \\" for row in rows)


def save_table(filename, lines):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / filename
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved: {path}")


def generate_transport_table(df):
    rate_col = "transport_non_diag_rate_pct_mean"
    max_col = "transport_max_diagonal_gain_rel_pct_max"

    selected = df[
        (df[rate_col].fillna(0) > 0)
        | df[max_col].notna()
    ]

    rows = []

    for _, row in selected.iterrows():
        rows.append(
            [
                f"{latex_text(row['dataset'])} logits",
                fmt_value(
                    row,
                    "transport_non_diag_rate_pct_mean",
                    percent=True,
                ),
                fmt_mean_std(
                    row,
                    "transport_avg_diagonal_gain_rel_pct_mean",
                    "transport_avg_diagonal_gain_rel_pct_std",
                    percent=True,
                ),
                fmt_value(
                    row,
                    "transport_max_diagonal_gain_rel_pct_max",
                    percent=True,
                ),
            ]
        )

    save_table(
        "transport_summary.tex",
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\renewcommand{\arraystretch}{1.05}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Setting & Viol. & Avg. gain & Max gain \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:transp_summary}",
            r"\end{table}",
        ],
    )


def generate_soga_summary_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                latex_text(row["dataset"]),
                "--",
                "--",
                "--",
                fmt_mean_std(
                    row,
                    "dist_test_disagreement_avg_abs_error_mean",
                    "dist_test_disagreement_avg_abs_error_std",
                ),
                fmt_mean_std(
                    row,
                    "dist_test_disagreement_pearson_mean",
                    "dist_test_disagreement_pearson_std",
                ),
                # fmt_mean_std(
                #     row,
                #     "dist_test_disagreement_spearman_mean",
                #     "dist_test_disagreement_spearman_std",
                # ),
                fmt_mean_std(
                    row,
                    "dist_test_disagreement_slope_mean",
                    "dist_test_disagreement_slope_std",
                ),
            ]
        )

    save_table(
        "soga_summary.tex",
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"& \multicolumn{4}{c}{Logits} "
            r"& \multicolumn{4}{c}{Labels} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r"Dataset "
            r"& Mean error & Pearson & Spearman & Slope "
            r"& Mean error & Pearson & Spearman & Slope \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:soga_summary}",
            r"\end{table*}",
        ],
    )


def generate_bound_violations_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                latex_text(row["dataset"]),
                fmt_mean_std(
                    row,
                    "bound_violations_pct_of_violations_mean",
                    "bound_violations_pct_of_violations_std",
                ),
                fmt_mean_std(
                    row,
                    "bound_violations_avg_violation_when_violated_mean",
                    "bound_violations_avg_violation_when_violated_std",
                ),
                fmt_value(
                    row,
                    "bound_violations_max_violation_max",
                ),
            ]
        )

    save_table(
        "bound_violations.tex",
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\renewcommand{\arraystretch}{1.05}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Dataset & Viol. \% & Avg. viol. & Max viol. \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:emp_bound}",
            r"\end{table}",
        ],
    )


def generate_signed_deviation_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                latex_text(row["dataset"]),

                # MC - SOGA
                fmt_mean_std(
                    row,
                    "violation_gaps_MC_disagreement_minus_SOGA_mean_mean",
                    "violation_gaps_MC_disagreement_minus_SOGA_mean_std",
                ),
                fmt_mean_std(
                    row,
                    "violation_gaps_MC_disagreement_minus_SOGA_median_mean",
                    "violation_gaps_MC_disagreement_minus_SOGA_median_std",
                ),

                # MC - Test: stored in CSV as Test - MC
                fmt_mean_std(
                    row,
                    "violation_gaps_test_disagreement_minus_MC_disagreement_mean_mean",
                    "violation_gaps_test_disagreement_minus_MC_disagreement_mean_std",
                    sign=-1,
                ),
                fmt_mean_std(
                    row,
                    "violation_gaps_test_disagreement_minus_MC_disagreement_median_mean",
                    "violation_gaps_test_disagreement_minus_MC_disagreement_median_std",
                    sign=-1,
                ),

                # Test - SOGA
                fmt_mean_std(
                    row,
                    "violation_gaps_test_disagreement_minus_SOGA_mean_mean",
                    "violation_gaps_test_disagreement_minus_SOGA_mean_std",
                ),
                fmt_mean_std(
                    row,
                    "violation_gaps_test_disagreement_minus_SOGA_median_mean",
                    "violation_gaps_test_disagreement_minus_SOGA_median_std",
                ),
            ]
        )

    save_table(
        "signed_deviations.tex",
        [
            r"\begin{table*}[h]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"& \multicolumn{2}{c}{MC--SOGA} "
            r"& \multicolumn{2}{c}{MC--Test} "
            r"& \multicolumn{2}{c}{Test--SOGA} \\",
            r"\cmidrule(lr){2-3}"
            r"\cmidrule(lr){4-5}"
            r"\cmidrule(lr){6-7}",
            r"Dataset "
            r"& Mean SD & Median SD "
            r"& Mean SD & Median SD "
            r"& Mean SD & Median SD \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{"
            r"Signed deviations are computed on violating pairs only. "
            r"Positive values indicate that the first quantity is larger "
            r"than the second. For each seed, mean and median signed "
            r"deviations are computed across violating pairs. "
            r"Entries report mean $\pm$ standard deviation across seeds."
            r"}",
            r"\label{tab:viol_diag}",
            r"\end{table*}",
        ],
    )



def main():
    df = load_results(CSV_PATHS)

    required_columns = {"dataset", "n_seeds"}

    if not required_columns.issubset(df.columns):
        missing = required_columns - set(df.columns)
        raise KeyError(f"Missing columns: {sorted(missing)}")

    generate_transport_table(df)
    generate_soga_summary_table(df)
    generate_bound_violations_table(df)
    generate_signed_deviation_table(df)
    generate_three_way_table(df)
if __name__ == "__main__":
    main()