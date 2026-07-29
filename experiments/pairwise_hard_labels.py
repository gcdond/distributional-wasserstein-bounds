import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.metrics import accuracy_difference
from experiments.hard_labels_distances import (
    wasserstein_distance_two_sklearn_mlps_hard_labels,
)
from utils.empirical_wass import empirical_joint_w2





def sample_pairs(n_items, max_pairs=None, random_seed=0):
    all_pairs = list(itertools.combinations(range(n_items), 2))

    if max_pairs is None or max_pairs >= len(all_pairs):
        return all_pairs

    rng = np.random.default_rng(random_seed)
    sel = rng.choice(len(all_pairs), size=max_pairs, replace=False)

    return [all_pairs[k] for k in sel]


def _run_hard_labels_pairwise_analysis(
    population,
    n_pruned_soga,
    pairs,
    input_gm=None,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
    n_components_tournament=None,
    binary_labels=False,
):
    rows = []

    for i, j in tqdm(pairs, desc=f"Processing pairs (K={n_pruned_soga})"):
        item_i = population[i]
        item_j = population[j]

        if binary_labels:
            disagreement = binary_mc_disagreement_from_pair(item_i, item_j)
        else:
            disagreement = mc_disagreement_from_pair(item_i, item_j)
        accuracy_diff = accuracy_difference(item_i["accuracy"], item_j["accuracy"])
        gw2_val,_ = wasserstein_distance_two_sklearn_mlps_hard_labels(
            mlp_a=item_i["mlp"],
            mlp_b=item_j["mlp"],
            n_components=n_pruned_soga,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
            return_details=False,
            n_components_tournament=n_components_tournament,
            binary_labels=binary_labels,
        )

        if gw2_val > 2.1:
            raise ValueError(
                f"GW2 value {gw2_val} is larger than 2, which is unexpected for hard-label GMs. "
                f"Iteration: ({i}, {j})"
            )

        dist = np.sqrt(gw2_val)
        gw2_val = float(gw2_val)/2
        rows.append(
            {
                "i": i,
                "j": j,
                "model_id_i": item_i.get("model_id", i),
                "model_id_j": item_j.get("model_id", j),
                "n_pruned_i": item_i.get("n_pruned_model", np.nan),
                "n_pruned_j": item_j.get("n_pruned_model", np.nan),
                "disagreement": disagreement,
                "accuracy_diff": accuracy_diff,
                "gw2": gw2_val,
                "wasserstein": dist,
                "dist": gw2_val,
            }
        )

    return pd.DataFrame(rows)


def mc_disagreement_from_pair(item_i, item_j, mc_logits_key="mc_logits"):
    logits_i = np.asarray(item_i[mc_logits_key])
    logits_j = np.asarray(item_j[mc_logits_key])

    if logits_i.shape != logits_j.shape:
        raise ValueError(
            f"MC logits shapes do not match: {logits_i.shape} vs {logits_j.shape}"
        )

    pred_i = np.argmax(logits_i, axis=1)
    pred_j = np.argmax(logits_j, axis=1)

    return float(np.mean(pred_i != pred_j))


def binary_mc_disagreement_from_pair(item_i, item_j, mc_logits_key="mc_logits"):
    scores_i = np.asarray(item_i[mc_logits_key], dtype=float)
    scores_j = np.asarray(item_j[mc_logits_key], dtype=float)

    if scores_i.shape != scores_j.shape:
        raise ValueError(
            f"MC logits shapes do not match: {scores_i.shape} vs {scores_j.shape}"
        )

    if scores_i.ndim == 2 and scores_i.shape[1] == 1:
        scores_i = scores_i[:, 0]
        scores_j = scores_j[:, 0]
    else:
        scores_i = np.ravel(scores_i)
        scores_j = np.ravel(scores_j)

    pred_i = scores_i > 0.0
    pred_j = scores_j > 0.0

    return float(np.mean(pred_i != pred_j))


def summarize_bound_violations(results):
    '''
    It requires columns: "accuracy_diff", "wasserstein", and optionally "is_diag".
    '''
    if results.empty:
        return pd.DataFrame(
            [{
                "% of violations": 0.0,
                "% of violations when is_diag is True": 0.0,
                "avg violation when violated": 0.0,
                "std violation when violated": 0.0,
                "max violation": 0.0,
                "% avg violation": 0.0,
                "max % violation": 0.0,
            }]
        )

    violation = results["accuracy_diff"] - results["wasserstein"]
    violated = violation > 0
    is_diag = results["is_diag"] if "is_diag" in results else pd.Series(False, index=results.index)

    if violated.any():
        violated_values = violation.loc[violated]
        avg_violation = violated_values.mean()
        std_violation = violated_values.std() if violated_values.shape[0] > 1 else 0.0
        max_violation = violated_values.max()

        pct_violated_values = 100.0 * violated_values / results.loc[violated, "wasserstein"]
        avg_pct_violation = pct_violated_values.mean()
        max_pct_violation = pct_violated_values.max()
    else:
        avg_violation = 0.0
        std_violation = 0.0
        max_violation = 0.0
        avg_pct_violation = 0.0
        max_pct_violation = 0.0

    if is_diag.any():
        violated_when_diag = violated & is_diag
        pct_violations_when_diag = 100.0 * violated_when_diag.sum() / is_diag.sum()
    else:
        pct_violations_when_diag = 0.0

    return pd.DataFrame(
        [{
            "% of violations": 100.0 * violated.mean(),
            "% of violations is_diag": pct_violations_when_diag,
            "avg violation when violated": avg_violation,
            "std violation when violated": std_violation,
            "max violation": max_violation,
            "% avg violation": avg_pct_violation,
            "max % violation": max_pct_violation,
        }]
    )


def summarize_violation_gaps(results) :   #signed quantities...
    v = results[results["accuracy_diff"] > results["wasserstein"]]

    gaps = pd.DataFrame({
        "test_disagreement - MC_disagreement": v["test_disagreement"] - v["disagreement"],
        "test_disagreement - SOGA": v["test_disagreement"] - v["dist"],
        "MC_disagreement - SOGA": v["disagreement"] - v["dist"],
    })

    return pd.DataFrame({
        "mean": gaps.mean(),
        "q1": gaps.quantile(0.25),
        "median": gaps.median(),
        "q3": gaps.quantile(0.75),
    })





def run_hard_labels_resolution_sweep_vs_disagreement(
    population,
    n_pruned_soga,
    n_pruned_soga_sweep_iterations,
    input_gm=None,
    max_pairs=None,
    random_seed=0,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
    n_components_tournament=None,
    binary_labels  =False,
):
    if n_pruned_soga_sweep_iterations is None:
        raise ValueError("n_pruned_soga_sweep_iterations must be an integer for the sweep.")

    if int(n_pruned_soga_sweep_iterations) < 1:
        raise ValueError("n_pruned_soga_sweep_iterations must be >= 1.")

    k_max = int(n_pruned_soga)
    n_iterations = int(n_pruned_soga_sweep_iterations)
    k_values = np.unique(np.round(np.linspace(1, k_max, n_iterations)).astype(int))

    pairs = sample_pairs(
        len(population),
        max_pairs=max_pairs,
        random_seed=random_seed,
    )

    sweep_frames = []
    for k in k_values:
        results_k = _run_hard_labels_pairwise_analysis(
            population=population,
            n_pruned_soga=int(k),
            pairs=pairs,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
            n_components_tournament=int(k),
            binary_labels=binary_labels,
        ).copy()

        results_k["K"] = int(k)
        results_k["absolute_error_wasserstein_vs_disagreement"] = np.abs(
            results_k["dist"] - results_k["disagreement"]
        )
        sweep_frames.append(results_k)

    if not sweep_frames:
        return pd.DataFrame(
            columns=[
                "K",
                "i",
                "j",
                "model_id_i",
                "model_id_j",
                "n_pruned_i",
                "n_pruned_j",
                "wasserstein",
                "disagreement",
                "accuracy_diff",
                "absolute_error_wasserstein_vs_disagreement", # here it is W^2/2 (on euclidean space, equivalent to W1 on l1 space)
                "gw2",
                "dist",
            ]
        )

    results = pd.concat(sweep_frames, ignore_index=True)
    return results[
        [
            "K",
            "i",
            "j",
            "model_id_i",
            "model_id_j",
            "n_pruned_i",
            "n_pruned_j",
            "wasserstein",
            "disagreement",
            "accuracy_diff",
            "absolute_error_wasserstein_vs_disagreement",
            "gw2",
            "dist",
        ]
    ]



def run_surrogate_hard_labels_vs_disagreement(
    population,
    n_pruned_soga,
    input_gm=None,
    max_pairs=None,
    random_seed=0,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
    n_components_tournament=None,
    binary_labels=False,
    X_test=None,
    empirical_w2_samples=500,
):
    rows = []
    pairs = sample_pairs(
        len(population),
        max_pairs=max_pairs,
        random_seed=random_seed,
    )
    if X_test is not None:
        rng = np.random.default_rng(random_seed)
        n = min(empirical_w2_samples, len(X_test))
        empirical_idx = rng.choice(len(X_test), size=n, replace=False)
        X_empirical = np.asarray(X_test)[empirical_idx]
    for i, j in tqdm(pairs, desc="Processing pairs"):
        item_i = population[i]
        item_j = population[j]

        if binary_labels:
            disagreement = binary_mc_disagreement_from_pair(item_i, item_j)
        else:
            disagreement = mc_disagreement_from_pair(item_i, item_j)

        accuracy_diff = accuracy_difference(item_i["accuracy"], item_j["accuracy"])
        if (
            X_test is not None
            and "pred" in item_i
            and "pred" in item_j
        ):
            pred_i = np.asarray(item_i["pred"])[empirical_idx]
            pred_j = np.asarray(item_j["pred"])[empirical_idx]

            if binary_labels:
                output_i = pred_i
                output_j = pred_j
            else:
                classes = np.asarray(item_i["mlp"].classes_)

                output_i = (
                    pred_i[:, None] == classes[None, :]
                ).astype(float)

                output_j = (
                    pred_j[:, None] == classes[None, :]
                ).astype(float)

            empirical_w2 = empirical_joint_w2(
                X_empirical,
                output_i,
                output_j,
            )
        else:
            empirical_w2 = float("nan")
        empirical_w2 = (
            empirical_w2**2
            if binary_labels
            else empirical_w2**2 / 2
        )
        gw2_val, transp_details = wasserstein_distance_two_sklearn_mlps_hard_labels(
            mlp_a=item_i["mlp"],
            mlp_b=item_j["mlp"],
            n_components=n_pruned_soga,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
            return_details=False,
            n_components_tournament=n_components_tournament,
            binary_labels=binary_labels,
        )

        if gw2_val > 2.1:
            raise ValueError(
                f"GW2 value {gw2_val} is larger than 2, which is unexpected for hard-label GMs. "
                f"Iteration: ({i}, {j})"
            )

        if binary_labels:
            dist = gw2_val
        else:
            dist = float(gw2_val) / 2

        rows.append(
            {
                "i": i,
                "j": j,
                "model_id_i": item_i.get("model_id", i),
                "model_id_j": item_j.get("model_id", j),
                "n_pruned_i": item_i.get("n_pruned_model", np.nan),
                "n_pruned_j": item_j.get("n_pruned_model", np.nan),
                "disagreement": disagreement,
                "accuracy_diff": accuracy_diff,
                "gw2": gw2_val,
                "wasserstein": dist,
                "dist": dist,
                "is_diag": transp_details["is_diag"],
                "off_diag_mass": transp_details["off_diag_mass"],
                "cost_off_diag": transp_details["cost_off_diag"],
                "diagonal_gain": transp_details["diagonal_gain"],
                "diagonal_gain_rel": transp_details["diagonal_gain_rel"],
                "empirical_w2": empirical_w2,
            }
        )

    df = pd.DataFrame(rows)

    transp_summary = {
        "n_pairs": len(df),
        "diag_rate": float(df["is_diag"].mean()),
        "non_diag_rate": float((~df["is_diag"]).mean()),
        "avg_off_diag_mass": float(df["off_diag_mass"].mean()),
        "max_off_diag_mass": float(df["off_diag_mass"].max()),
        "avg_cost_off_diag": float(df["cost_off_diag"].mean()),
        "max_cost_off_diag": float(df["cost_off_diag"].max()),
        "avg_off_diag_mass_when_non_diag": float(df.loc[~df["is_diag"], "off_diag_mass"].mean()),
        "avg_cost_off_diag_when_non_diag": float(df.loc[~df["is_diag"], "cost_off_diag"].mean()),
        "avg_diagonal_gain": float(df.loc[~df["is_diag"], "diagonal_gain"].mean()),
        "avg_diagonal_gain_rel": float(df.loc[~df["is_diag"], "diagonal_gain_rel"].mean()),
        "std_diagonal_gain_rel": (
            float(df.loc[~df["is_diag"], "diagonal_gain_rel"].std()) if len(df.loc[~df["is_diag"], "diagonal_gain_rel"]) > 1 else 0.0
        ),
        "max_diagonal_gain": float(df.loc[~df["is_diag"], "diagonal_gain"].max()),
        "max_diagonal_gain_rel": float(df.loc[~df["is_diag"], "diagonal_gain_rel"].max()),
        "avg_diag_rel_gain_global": float(df.loc[~df["is_diag"], "diagonal_gain"].sum() / df["gw2"].sum()) if df["gw2"].sum() > 1e-12 else 0.0,
        "global_diag_gain_rel": float(df.loc[~df["is_diag"], "diagonal_gain"].sum() / df["gw2"].sum()) if df["gw2"].sum() > 1e-12 else 0.0,

    }


    return df, transp_summary

def summarize_bound_violations_regression(results):
    '''
    It requires columns: "delta_mee", "dist", and optionally "is_diag".
    '''
    if results.empty:
        return pd.DataFrame(
            [{
                "% of violations": 0.0,
                "% of violations when is_diag is True": 0.0,
                "avg violation when violated": 0.0,
                "std violation when violated": 0.0,
                "max violation": 0.0,
                "% avg violation": 0.0,
                "max % violation": 0.0,
            }]
        )

    violation = results["delta_mee"] - results["dist"]
    violated = violation > 0
    is_diag = results["is_diag"] if "is_diag" in results else pd.Series(False, index=results.index)

    if violated.any():
        violated_values = violation.loc[violated]
        avg_violation = violated_values.mean()
        std_violation = violated_values.std() if violated_values.shape[0] > 1 else 0.0
        max_violation = violated_values.max()

        pct_violated_values = 100.0 * violated_values / results.loc[violated, "dist"]
        avg_pct_violation = pct_violated_values.mean()
        max_pct_violation = pct_violated_values.max()
    else:
        avg_violation = 0.0
        std_violation = 0.0
        max_violation = 0.0
        avg_pct_violation = 0.0
        max_pct_violation = 0.0

    if is_diag.any():
        violated_when_diag = violated & is_diag
        pct_violations_when_diag = 100.0 * violated_when_diag.sum() / is_diag.sum()
    else:
        pct_violations_when_diag = 0.0

    return pd.DataFrame(
        [{
            "% of violations": 100.0 * violated.mean(),
            "% of violations is_diag": pct_violations_when_diag,
            "avg violation when violated": avg_violation,
            "std violation when violated": std_violation,
            "max violation": max_violation,
            "% avg violation": avg_pct_violation,
            "max % violation": max_pct_violation,
        }]
    )