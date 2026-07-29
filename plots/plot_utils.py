# plots/plotting.py

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

PAPER_COLOR = "#333333"


def _apply_paper_style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(axis="both", which="major", labelsize=10, width=0.8)
    ax.grid(True, linewidth=0.4, alpha=0.25)

    ax.set_axisbelow(True)

def print_summary_and_correlations(results, columns, population=None):

    results# = results.copy()

    # Optionally enrich results with empirical test-set disagreement.
    if "test_disagreement" in columns and "test_disagreement" not in results.columns:
        if population is None:
            print("Requested 'test_disagreement' but no population was provided.")
        else:
            from utils.metrics import disagreement_rate

            test_disags = []
            for _, row in results.iterrows():
                if "i" in row and "j" in row:
                    i = int(row["i"])
                    j = int(row["j"])
                elif "model_id_i" in row and "model_id_j" in row:
                    i = int(row["model_id_i"])
                    j = int(row["model_id_j"])
                else:
                    i, j = None, None

                if i is None or j is None:
                    test_disags.append(float("nan"))
                elif "pred" in population[i] and "pred" in population[j]:
                    test_disags.append(disagreement_rate(population[i]["pred"], population[j]["pred"]))
                else:
                    test_disags.append(float("nan"))
                    
            results["test_disagreement"] = np.asarray(test_disags, dtype=float)
            # results["test_disagreement"] = pd.Series(test_disags)

    columns = [c for c in columns if c in results.columns]

    if not columns:
        print("No requested columns are present in results.")
        return

    numeric = results[columns].apply(pd.to_numeric, errors="coerce")

    print("\nSummary:")
    # print(numeric.describe())

    if len(columns) >= 2:
        print("\nSpearman correlation:")
        print(numeric.corr(method="spearman"))

        print("\nPearson correlation:")
        print(numeric.corr(method="pearson"))

        print("\nAverage absolute error:")
        mae = pd.DataFrame(index=columns, columns=columns, dtype=float)
        mae_median = pd.DataFrame(index=columns, columns=columns, dtype=object)
        for col_a in columns:
            for col_b in columns:
                abs_diff = np.abs(
                    numeric[col_a].to_numpy(dtype=np.float64) - numeric[col_b].to_numpy(dtype=np.float64)
                )
                mae.loc[col_a, col_b] = float(np.mean(abs_diff))
                q1 = float(np.percentile(abs_diff, 25))
                median = float(np.percentile(abs_diff, 50))
                q3 = float(np.percentile(abs_diff, 75))
                mae_median.loc[col_a, col_b] = f"{median:.6g} [{q1:.6g}, {q3:.6g}]"
        print(mae)
        print("\nMedian [q1, q3] of absolute error:")
        print(mae_median)
    else:
        print("\nNot enough columns for correlation matrices.")

    # Prefer dist and mee if both exist; otherwise fall back to the first two available columns.
    if "dist" in results.columns and "mee" in results.columns:
        y_name, x_name = "dist", "mee"
    elif len(columns) >= 2:
        y_name, x_name = columns[0], columns[1]
    else:
        print("\nNot enough columns for slope / distance comparison.")
        return

    x = pd.to_numeric(results[x_name], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(results[y_name], errors="coerce").to_numpy(dtype=np.float64)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        print(f"\nNot enough valid paired values for {y_name} vs {x_name}.")
        return

    slope, intercept = np.polyfit(x, y, deg=1)
    print(f"\nSlope {y_name} vs {x_name}:")
    print(f"slope: {slope}")
    print(f"intercept: {intercept}")

    mean_abs_diff = float(np.mean(np.abs(y - x)))
    print(f"\nMean absolute difference between {y_name} and {x_name}:")
    print(mean_abs_diff)

def print_latex_bound_violations(summary, decimals=3): #when delta accuracy is greater than wasserstein distance
    s = summary.iloc[0] if isinstance(summary, pd.DataFrame) else summary

    def fmt(x):
        return f"{float(x):.{decimals}f}"
    print(
        f"{fmt(s['% of violations'])} & "
        f"{fmt(s['avg violation when violated'])} $\\pm$ "
        f"{fmt(s['std violation when violated'])} & "
        f"{fmt(s['max violation'])} & "
    )

def print_latex_pairwise_summary(results, x_name, y_name, n_decimals=3):
    numeric = results[[x_name, y_name]].apply(
        pd.to_numeric,
        errors="coerce",
    )

    valid = (
        np.isfinite(numeric[x_name])
        & np.isfinite(numeric[y_name])
    )
    numeric = numeric.loc[valid]

    x = numeric[x_name].to_numpy(dtype=np.float64)
    y = numeric[y_name].to_numpy(dtype=np.float64)

    if len(x) == 0:
        avg_abs_error = float("nan")
        abs_error_std = float("nan")
        avg_relative_increase = float("nan")
        relative_increase_std = float("nan")
        pearson = float("nan")
        spearman = float("nan")
        slope = float("nan")

    else:
        # Absolute error
        abs_error = np.abs(x - y)

        avg_abs_error = float(np.mean(abs_error))
        abs_error_std = (
            float(np.std(abs_error, ddof=1))
            if len(abs_error) > 1
            else 0.0
        )

        # Relative increase of x with respect to y, expressed as a percentage.
        # Entries where y is zero are excluded.
        valid_relative = ~np.isclose(y, 0.0)

        if np.any(valid_relative):
            relative_increase = (
                (x[valid_relative] - y[valid_relative])
                / np.abs(y[valid_relative])
            ) * 100.0

            avg_relative_increase = float(np.mean(relative_increase))
            relative_increase_std = (
                float(np.std(relative_increase, ddof=1))
                if len(relative_increase) > 1
                else 0.0
            )
        else:
            avg_relative_increase = float("nan")
            relative_increase_std = float("nan")

        # Correlations and fitted slope
        if len(x) > 1:
            pearson = float(
                pd.Series(x).corr(pd.Series(y), method="pearson")
            )
            spearman = float(
                pd.Series(x).corr(pd.Series(y), method="spearman")
            )
            slope = float(np.polyfit(x, y, deg=1)[0])
        else:
            pearson = float("nan")
            spearman = float("nan")
            slope = float("nan")

    table = pd.DataFrame(
        [
            {
                "avg abs error $\\pm$ std": (
                    f"${avg_abs_error:.{n_decimals}f}"
                    f" \\pm {abs_error_std:.{n_decimals}f}$"
                ),
                "avg relative increase $\\pm$ std": (
                    f"${avg_relative_increase:.{n_decimals}f}"
                    f" \\pm {relative_increase_std:.{n_decimals}f}\\%$"
                ),
                "pearson": f"{pearson:.{n_decimals}f}",
                "spearman": f"{spearman:.{n_decimals}f}",
                "slope": f"{slope:.{n_decimals}f}",
            }
        ]
    )

    print(table.to_latex(index=False, escape=False))


def print_latex_three_way_pairwise_summary(results, columns, n_decimals=3):
    if len(columns) != 3:
        raise ValueError("print_latex_three_way_pairwise_summary expects exactly 3 columns.")

    numeric = results[columns].apply(pd.to_numeric, errors="coerce")

    def _pair_stats(col_a, col_b):
        pair = numeric[[col_a, col_b]]
        pair = pair[np.isfinite(pair[col_a]) & np.isfinite(pair[col_b])]

        x = pair[col_a].to_numpy(dtype=np.float64)
        y = pair[col_b].to_numpy(dtype=np.float64)

        if len(x) == 0:
            corr = float("nan")
            avg_abs_error = float("nan")
            abs_error_std = float("nan")
        else:
            corr = float(pd.Series(x).corr(pd.Series(y), method="pearson")) if len(x) > 1 else float("nan")
            abs_error = np.abs(x - y)
            avg_abs_error = float(np.mean(abs_error))
            abs_error_std = float(np.std(abs_error, ddof=1)) if len(abs_error) > 1 else 0.0

        return corr, avg_abs_error, abs_error_std

    pair_specs = [
        (columns[1], columns[0], f"{columns[1]}-{columns[0]}") ,
        (columns[1], columns[2], f"{columns[1]}-{columns[2]}") ,
        (columns[2], columns[0], f"{columns[2]}-{columns[0]}") ,
    ]

    row = {}
    for col_a, col_b, label in pair_specs:
        corr, avg_abs_error, abs_error_std = _pair_stats(col_a, col_b)
        row[f"{label} corr"] = f"{corr:.{n_decimals}f}"
        row[f"{label} avg abs error $\\pm$ std"] = (
            f"{avg_abs_error:.{n_decimals}f} $\\pm$ {abs_error_std:.{n_decimals}f}"
        )

    table = pd.DataFrame([row])
    print(table.to_latex(index=False, escape=False))

def summarize_violation_gaps_latex(results, decimals=3, print_latex=True):
    v = results[results["accuracy_diff"] > results["wasserstein"]].copy()

    gaps = {
        "MC-SOGA": v["disagreement"] - v["dist"],
        "MC-Test": v["disagreement"] - v["test_disagreement"],
        "Test-SOGA": v["test_disagreement"] - v["dist"],
    }

    def fmt(x):
        return f"{x:.{decimals}f}"

    row = {}

    for name, values in gaps.items():
        mean = values.mean()
        sd = values.std()
        q1 = values.quantile(0.25)
        median = values.median()
        q3 = values.quantile(0.75)

        row[f"{name} Mean ± SD"] = f"{fmt(mean)} ± {fmt(sd)}"
        row[f"{name} Median [Q1,Q3]"] = (
            f"{fmt(median)} [{fmt(q1)}, {fmt(q3)}]"
        )

    df = pd.DataFrame([row])

    if print_latex:
        print(" & ".join(df.iloc[0].astype(str)) + r" \\")

    return df
def print_latex_transport_summary(summary, decimals=3):
    if isinstance(summary, pd.DataFrame):
        s = summary.iloc[0].to_dict()
    else:
        s = summary

    def pct(x):
        return f"{100 * float(x):.{decimals}f}\\%"

    non_diag_rate = pct(s["non_diag_rate"])
    avg_gain = pct(s["avg_diagonal_gain_rel"])
    max_gain = pct(s["max_diagonal_gain_rel"])

    print(
        f"{non_diag_rate} & "
        f"{avg_gain}  & "
        f"{max_gain} \\\\"
    )
def plot_scatter(
    results,
    x,
    y,
    xlabel=None,
    ylabel=None,
    color=None,
    color_label=None,
    identity_line=False,
    save_path=None,
    show=True,
):
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)

    if color is None:
        ax.scatter(
            results[x],
            results[y],
            s=28,
            color=PAPER_COLOR,
            alpha=0.85,
            linewidths=0,
        )
    else:
        sc = ax.scatter(
            results[x],
            results[y],
            c=color,
            s=30,
            alpha=0.85,
            linewidths=0,
            cmap="viridis",
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(color_label, fontsize=10)
        cbar.ax.tick_params(labelsize=9, width=0.8)

    if identity_line:
        lo = min(results[x].min(), results[y].min())
        hi = max(results[x].max(), results[y].max())
        ax.plot(
            [lo, hi],
            [lo, hi],
            linestyle="--",
            linewidth=1.0,
            color=PAPER_COLOR,
            alpha=0.8,
        )

    ax.set_xlabel(xlabel or x, fontsize=11)
    ax.set_ylabel(ylabel or y, fontsize=11)

    _apply_paper_style(ax)

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()




def _pairwise_summary_row(results, x_name, y_name, prefix):
    numeric = results[[x_name, y_name]].apply(pd.to_numeric, errors="coerce")

    valid = np.isfinite(numeric[x_name]) & np.isfinite(numeric[y_name])
    numeric = numeric.loc[valid]

    x = numeric[x_name].to_numpy(dtype=np.float64)
    y = numeric[y_name].to_numpy(dtype=np.float64)

    if len(x) == 0:
        avg_abs_error = float("nan")
        avg_relative_increase = float("nan")
        pearson = float("nan")
        spearman = float("nan")
        slope = float("nan")
    else:
        abs_error = np.abs(x - y)
        avg_abs_error = float(np.mean(abs_error))

        valid_relative = ~np.isclose(y, 0.0)
        if np.any(valid_relative):
            relative_increase = (
                np.abs((x[valid_relative] - y[valid_relative]))
                / np.abs(y[valid_relative])
            ) * 100.0
            avg_relative_increase = float(np.mean(relative_increase))
        else:
            avg_relative_increase = float("nan")

        if len(x) > 1:
            pearson = float(pd.Series(x).corr(pd.Series(y), method="pearson"))
            spearman = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
            slope = float(np.polyfit(x, y, deg=1)[0])
        else:
            pearson = float("nan")
            spearman = float("nan")
            slope = float("nan")

    return {
        f"{prefix}_avg_abs_error": avg_abs_error,
        f"{prefix}_avg_relative_increase": avg_relative_increase,
        f"{prefix}_pearson": pearson,
        f"{prefix}_spearman": spearman,
        f"{prefix}_slope": slope,
    }

def _three_way_pairwise_summary_row(results, columns, prefix):
    if len(columns) != 3:
        raise ValueError("_three_way_pairwise_summary_row expects exactly 3 columns.")

    numeric = results[columns].apply(pd.to_numeric, errors="coerce")

    def _pair_stats(col_a, col_b):
        pair = numeric[[col_a, col_b]]
        pair = pair[np.isfinite(pair[col_a]) & np.isfinite(pair[col_b])]

        x = pair[col_a].to_numpy(dtype=np.float64)
        y = pair[col_b].to_numpy(dtype=np.float64)

        if len(x) == 0:
            corr = float("nan")
            avg_abs_error = float("nan")
        else:
            corr = float(pd.Series(x).corr(pd.Series(y), method="pearson")) if len(x) > 1 else float("nan")
            avg_abs_error = float(np.mean(np.abs(x - y)))

        return corr, avg_abs_error

    row = {}
    for col_a, col_b, label in [
        (columns[1], columns[0], f"{columns[1]}_{columns[0]}"),
        (columns[1], columns[2], f"{columns[1]}_{columns[2]}"),
        (columns[2], columns[0], f"{columns[2]}_{columns[0]}"),
    ]:
        corr, avg_abs_error = _pair_stats(col_a, col_b)
        row[f"{prefix}_{label}_corr"] = corr
        row[f"{prefix}_{label}_avg_abs_error"] = avg_abs_error

    return row


def _transport_summary_row(summary, prefix):
    if isinstance(summary, pd.DataFrame):
        s = summary.iloc[0].to_dict()
    else:
        s = summary

    return {
        # Non-diagonal transport frequency
        f"{prefix}_non_diag_rate_pct": 100.0 * float(s["non_diag_rate"]),

        # Absolute transport gain from allowing non-diagonal coupling
        f"{prefix}_avg_diagonal_gain": float(s["avg_diagonal_gain"]),
        f"{prefix}_max_diagonal_gain": float(s["max_diagonal_gain"]),

        # Relative transport gain from allowing non-diagonal coupling
        f"{prefix}_avg_diagonal_gain_rel_pct": 100.0 * float(
            s["avg_diagonal_gain_rel"]
        ),
        f"{prefix}_max_diagonal_gain_rel_pct": 100.0 * float(
            s["max_diagonal_gain_rel"]
        ),

        # # Global relative gain over all pairs
        f"{prefix}_global_diag_gain_rel_pct": 100.0 * float(
            s["global_diag_gain_rel"]
        ),
    }
