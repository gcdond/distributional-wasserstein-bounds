from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

CSV_PATHS = [
    Path("results/labels/iris/aggregated_results.csv"),
    Path("results/labels/wine/aggregated_results.csv"),
    Path("results/labels/mnist_PCA_50/aggregated_results.csv"),
    Path("results/labels/mnist_binary/aggregated_results.csv"),
    Path("results/labels/mnist/aggregated_results.csv"),
    Path("results/labels/fmnist/aggregated_results.csv"),
]

LOGIT_PATHS = [
    Path("results/logits/wine/aggregated_results.csv"),
    Path("results/logits/iris/aggregated_results.csv"),
    Path("results/logits/mnist_binary/aggregated_results.csv"),
    Path("results/logits/mnist_PCA_50/aggregated_results.csv"),
    Path("results/logits/mnist/aggregated_results.csv"),
    Path("results/logits/fmnist/aggregated_results.csv"),
]

REGRESSION_PATHS = [
    Path("results/regression/california/aggregated_results.csv"),
    Path("results/regression/appliances_energy/aggregated_results.csv"),
    Path("results/regression/diabetes/aggregated_results.csv"),
    Path("results/regression/energy_efficiency/aggregated_results.csv"),
    Path("results/regression/aids/aggregated_results.csv"),
    Path("results/regression/superconductivity/aggregated_results.csv"), 
]

OUTPUT_DIR = Path("latex_tables")


# ============================================================
# Dataset ordering / labels
# ============================================================

DATASET_ORDER = [
    "wine",
    "iris",
    "mnist_PCA_50",
    "mnist",
    "fmnist",
    "mnist_binary",
]

REGRESSION_DATASET_ORDER = [
    "california",
    "diabetes",
    "appliances_energy",
    "energy_efficiency",
    "aids",
    "superconductivity",
]

DATASET_LABELS = {
    "wine": "Wine",
    "iris": "Iris",
    "mnist_PCA_50": "PCA MNIST",
    "mnist": "MNIST",
    "fmnist": "FMNIST",
    "mnist_binary": "Bin. MNIST",
    "california": "Cal. Housing",
    "diabetes": "Diabetes",
    "appliances_energy": "App. Energy",
    "energy_efficiency": "En. Efficiency",
    "superconductivity": "Supercond.",
    "aids": "AIDS clin. tr."
}


# ============================================================
# Generic utilities
# ============================================================

def load_results(paths, dataset_order):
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
        categories=dataset_order,
        ordered=True,
    )

    return merged.sort_values("dataset").reset_index(drop=True)


def latex_text(value):
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
    )


def dataset_label(dataset):
    return latex_text(DATASET_LABELS.get(str(dataset), dataset))


def latex_rows(rows):
    return "\n".join(" & ".join(row) + r" \\" for row in rows)


def save_table(filename, lines):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / filename
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved: {path}")


def fmt_mean_std(row, mean_col, std_col, *, percent=False, sign=1, n_digits=3):
    if row is None:
        return "--"

    if mean_col not in row.index:
        return "--"

    mean = row[mean_col]

    if pd.isna(mean):
        return "--"

    mean *= sign
    suffix = r"\%" if percent else ""

    if std_col not in row.index:
        return f"${mean:.{n_digits}f}{suffix}$"

    std = row[std_col]

    if pd.isna(std):
        return f"${mean:.{n_digits}f}{suffix}$"

    return f"${mean:.{n_digits}f} \\pm {std:.{n_digits}f}{suffix}$"


def fmt_value(row, column, *, percent=False, sign=1, n_digits=3):
    if column not in row.index:
        return "--"

    value = row[column]

    if pd.isna(value):
        return "--"

    value *= sign
    suffix = r"\%" if percent else ""

    return f"${value:.{n_digits}f}{suffix}$"


def require_columns(df, required_columns, name):
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise KeyError(f"Missing {name} columns: {sorted(missing)}")


# ============================================================
# Classification / logits tables
# ============================================================

def generate_three_way_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                dataset_label(row["dataset"]),

                # MC - SOGA
                fmt_mean_std(
                    row,
                    "three_way_disagreement_dist_corr_mean",
                    "three_way_disagreement_dist_corr_std",
                    n_digits=4,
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
                    n_digits=4,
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
                    n_digits=4,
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


def generate_transport_table(label_df, logit_df):
    rate_col = "transport_non_diag_rate_pct_mean"
    max_col = "transport_max_diagonal_gain_rel_pct_max"

    rows = []

    for dataset in DATASET_ORDER:
        for result_type, df in [
            ("labels", label_df),
            ("logits", logit_df),
        ]:
            matching_rows = df[df["dataset"].astype(str) == dataset]

            if matching_rows.empty:
                continue

            row = matching_rows.iloc[0]

            has_transport_results = (
                pd.notna(row.get(rate_col))
                and row[rate_col] > 0
            ) or pd.notna(row.get(max_col))

            if not has_transport_results:
                continue

            rows.append(
                [
                    f"{dataset_label(dataset)} {result_type}",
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


def generate_soga_summary_table(label_df, logit_df):
    rows = []

    logit_rows = {
        str(row["dataset"]): row
        for _, row in logit_df.iterrows()
    }

    for _, label_row in label_df.iterrows():
        dataset = str(label_row["dataset"])
        logit_row = logit_rows.get(dataset)

        rows.append(
            [
                dataset_label(dataset),

                # Logits
                fmt_mean_std(
                    logit_row,
                    "dist_test_rmse_avg_relative_increase_mean",
                    "dist_test_rmse_avg_relative_increase_std",
                ),
                fmt_mean_std(
                    logit_row,
                    "dist_test_rmse_pearson_mean",
                    "dist_test_rmse_pearson_std",
                    n_digits=4,
                ),
                fmt_mean_std(
                    logit_row,
                    "dist_test_rmse_slope_mean",
                    "dist_test_rmse_slope_std",
                ),

                # Labels
                fmt_mean_std(
                    label_row,
                    "dist_test_disagreement_avg_abs_error_mean",
                    "dist_test_disagreement_avg_abs_error_std",
                ),
                fmt_mean_std(
                    label_row,
                    "dist_test_disagreement_pearson_mean",
                    "dist_test_disagreement_pearson_std",
                    n_digits=4,
                ),
                fmt_mean_std(
                    label_row,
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
            r"& \multicolumn{3}{c}{Logits} "
            r"& \multicolumn{3}{c}{Labels} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Dataset "
            r"& Mean error & Pearson & Slope "
            r"& Mean error & Pearson & Slope \\",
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
                dataset_label(row["dataset"]),
                fmt_mean_std(
                    row,
                    "bound_violations_pct_of_violations_mean",
                    "bound_violations_pct_of_violations_std",
                    percent=True,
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

def debug_bound_violations_df(df):
    columns = [
        "dataset",
        "bound_violations_pct_of_violations_mean",
        "bound_violations_pct_of_violations_std",
        "bound_violations_avg_violation_when_violated_mean",
        "bound_violations_avg_violation_when_violated_std",
        "bound_violations_max_violation_max",
    ]

    print("\n=== Bound violations input dataframe ===")
    print(df[columns].to_string(index=False))

    print("\n=== Unique values per column ===")
    for column in columns[1:]:
        print(
            column,
            df[column].nunique(dropna=False),
            df[column].tolist(),
        )


        
def generate_signed_deviation_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                dataset_label(row["dataset"]),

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


# ============================================================
# Regression tables
# ============================================================

def generate_regression_three_way_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                dataset_label(row["dataset"]),

                # MC RMSE - SOGA
                fmt_mean_std(
                    row,
                    "three_way_rmse_dist_corr_mean",
                    "three_way_rmse_dist_corr_std",
                    n_digits=4,
                ),
                fmt_mean_std(
                    row,
                    "three_way_rmse_dist_avg_abs_error_mean",
                    "three_way_rmse_dist_avg_abs_error_std",
                ),

                # MC RMSE - Test RMSE
                fmt_mean_std(
                    row,
                    "three_way_rmse_test_rmse_corr_mean",
                    "three_way_rmse_test_rmse_corr_std",
                    n_digits=4,
                ),
                fmt_mean_std(
                    row,
                    "three_way_rmse_test_rmse_avg_abs_error_mean",
                    "three_way_rmse_test_rmse_avg_abs_error_std",
                ),

                # Test RMSE - SOGA
                fmt_mean_std(
                    row,
                    "three_way_test_rmse_dist_corr_mean",
                    "three_way_test_rmse_dist_corr_std",
                    n_digits=4,
                ),
                fmt_mean_std(
                    row,
                    "three_way_test_rmse_dist_avg_abs_error_mean",
                    "three_way_test_rmse_dist_avg_abs_error_std",
                ),
            ]
        )

    save_table(
        "regression_three_way_comparison.tex",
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
            r"Regression three-way comparison between Monte Carlo output RMS discrepancy, "
            r"test-set output RMS discrepancy, and the SOGA-based distance. "
            r"Entries report mean $\pm$ standard deviation across seeds."
            r"}",
            r"\label{tab:regression_three_way_comparison}",
            r"\end{table*}",
        ],
    )

def generate_regression_transport_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                dataset_label(row["dataset"]),

                # % non-diagonal transports
                fmt_mean_std(
                    row,
                    "transport_non_diag_rate_pct_mean",
                    "transport_non_diag_rate_pct_std",
                    percent=True,
                ),

                # average absolute gain
                fmt_mean_std(
                    row,
                    "transport_avg_diagonal_gain_mean",
                    "transport_avg_diagonal_gain_std",
                ),

                # maximum absolute gain
                fmt_value(
                    row,
                    "transport_max_diagonal_gain_max",
                ),

                # average relative gain
                fmt_mean_std(
                    row,
                    "transport_avg_diagonal_gain_rel_pct_mean",
                    "transport_avg_diagonal_gain_rel_pct_std",
                    percent=True,
                ),

                # maximum relative gain
                fmt_value(
                    row,
                    "transport_max_diagonal_gain_rel_pct_max",
                    percent=True,
                ),
            ]
        )

    save_table(
        "regression_transport_summary.tex",
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{1.05}",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Dataset "
            r"& Non-diag. \% "
            r"& Avg. abs. gain "
            r"& Max abs. gain "
            r"& Avg. rel. gain "
            r"& Max rel. gain \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{"
            r"Regression transport diagnostics. Non-diag. reports the percentage of "
            r"model pairs for which the optimal mixture transport is not diagonal. "
            r"Absolute gain is the reduction in transport cost obtained by the optimal "
            r"transport relative to the diagonal transport. Relative gain reports the "
            r"same quantity normalized by the diagonal transport cost."
            r"}",
            r"\label{tab:regression_transport_summary}",
            r"\end{table*}",
        ],
    )

def generate_regression_bound_violations_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                dataset_label(row["dataset"]),

                # 1) % violations ± std
                fmt_mean_std(
                    row,
                    "bound_pct_of_violations_mean",
                    "bound_pct_of_violations_std",
                    percent=True,
                ),

                # 2) avg violation when violated ± std
                fmt_mean_std(
                    row,
                    "bound_avg_violation_when_violated_mean",
                    "bound_avg_violation_when_violated_std",
                ),

                # 3) max violation
                fmt_value(
                    row,
                    "bound_max_violation_max",
                ),

                # 4) avg relative violation when violated ± std
                fmt_mean_std(
                    row,
                    "bound_pct_avg_violation_mean",
                    "bound_pct_avg_violation_std",
                    percent=True,
                ),

                # 5) max relative violation
                fmt_value(
                    row,
                    "bound_max_pct_violation_max",
                    percent=True,
                ),
            ]
        )

    save_table(
        "regression_bound_violations.tex",
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\renewcommand{\arraystretch}{1.08}",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Dataset "
            r"& Viol. \% "
            r"& Avg. viol. "
            r"& Max viol. "
            r"& Avg. rel. viol. "
            r"& Max rel. viol. \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{"
            r"Regression bound violation diagnostics for "
            r"$|\mathrm{MEE}(M)-\mathrm{MEE}(N)| \leq W_q(\rho_M,\rho_N)$. "
            r"Violation percentages are reported across model pairs. "
            r"Average violation magnitudes are computed only on violating pairs. "
            r"Relative violations are reported as percentages and normalized by the SOGA distance."
            r"}",
            r"\label{tab:regression_bound_violations}",
            r"\end{table*}",
        ],
    )

def generate_regression_soga_summary_table(df):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            [
                dataset_label(row["dataset"]),

                # Regression SOGA distance vs test RMS discrepancy
                # This is MARE, already stored as a percentage-like quantity.
                fmt_mean_std(
                    row,
                    "dist_test_rmse_avg_relative_increase_mean",
                    "dist_test_rmse_avg_relative_increase_std",
                ),
                fmt_mean_std(
                    row,
                    "dist_test_rmse_pearson_mean",
                    "dist_test_rmse_pearson_std",
                    n_digits=4,
                ),
                fmt_mean_std(
                    row,
                    "dist_test_rmse_slope_mean",
                    "dist_test_rmse_slope_std",
                ),
            ]
        )

    save_table(
        "regression_soga_summary.tex",
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\renewcommand{\arraystretch}{1.08}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Dataset & MARE (\%) & Pearson & Slope \\",
            r"\midrule",
            latex_rows(rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{"
            r"Regression comparison between test-set RMS discrepancy and "
            r"the SOGA-based Wasserstein distance. "
            r"MARE denotes Mean Absolute Relative Error. "
            r"Pearson is the Pearson correlation coefficient. "
            r"Slope is obtained by fitting the empirical RMS discrepancy "
            r"as a function of the SOGA distance."
            r"}",
            r"\label{tab:regression_soga_summary}",
            r"\end{table}",
        ],
    )

def main():
    label_df = load_results(CSV_PATHS, DATASET_ORDER)
    logit_df = load_results(LOGIT_PATHS, DATASET_ORDER)
    regression_df = load_results(REGRESSION_PATHS, REGRESSION_DATASET_ORDER)

    required_columns = {"dataset", "n_seeds"}

    require_columns(label_df, required_columns, "label")
    require_columns(logit_df, required_columns, "logit")
    require_columns(regression_df, required_columns, "regression")

    # Classification / logits tables
    generate_transport_table(label_df, logit_df)
    generate_soga_summary_table(label_df, logit_df)
    generate_bound_violations_table(label_df)
    generate_signed_deviation_table(label_df)
    generate_three_way_table(label_df)

    # Regression tables
    generate_regression_soga_summary_table(regression_df)
    generate_regression_three_way_table(regression_df)
    generate_regression_transport_table(regression_df)
    generate_regression_bound_violations_table(regression_df)


if __name__ == "__main__":
    main()