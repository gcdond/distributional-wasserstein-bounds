import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.Wasserstein_functions import GW2_fast as gw2
from utils.gm_slicer import split_joint_gm_into_two_views
import sys
import os
from utils.transport_plans import offdiag_mass_cost, diagonal_plan_cost,gaussian_input_cost_matrix
from utils.metrics import disagreement_rate
from utils.empirical_wass import empirical_joint_w2
sys.path.append(os.path.abspath(".."))

from soga_surrogate.joint_mlp_processing import joint_gm_from_two_sklearn_relu_mlps


def sample_pairs(n_items, max_pairs=None, random_seed=0):
    all_pairs = list(itertools.combinations(range(n_items), 2))
    if max_pairs is None or max_pairs >= len(all_pairs):
        return all_pairs

    rng = np.random.default_rng(random_seed)
    sel = rng.choice(len(all_pairs), size=max_pairs, replace=False)
    return [all_pairs[k] for k in sel]

def mc_rmse_from_pair(item_i, item_j, mc_logits_key="mc_logits"):
    logits_i = np.asarray(item_i[mc_logits_key])
    logits_j = np.asarray(item_j[mc_logits_key])

    if logits_i.shape != logits_j.shape:
        raise ValueError(
            f"MC logits shapes do not match: {logits_i.shape} vs {logits_j.shape}"
        )

    diff = logits_i - logits_j

    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))

def test_rmse_from_pair(item_i, item_j, test_logits_key="test_logits"):
    logits_i = np.asarray(item_i[test_logits_key])
    logits_j = np.asarray(item_j[test_logits_key])

    if logits_i.shape != logits_j.shape:
        raise ValueError(
            f"Test logits shapes do not match: {logits_i.shape} vs {logits_j.shape}"
        )

    diff = logits_i - logits_j
    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))


def _run_logits_pairwise_analysis(
    population,
    input_dim,
    output_dim,
    n_pruned_soga,
    pairs,
    input_gm=None,
    error_tolerance=1e-4,
):
    rows = []

    for i, j in tqdm(pairs, desc=f"Processing pairs (K={n_pruned_soga})"):
        item_i = population[i]
        item_j = population[j]

        rmse = mc_rmse_from_pair(item_i, item_j)

        pis, mus, sigmas = joint_gm_from_two_sklearn_relu_mlps(
            item_i["mlp"],
            item_j["mlp"],
            n_components=n_pruned_soga,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
        )

        pi0, mu0, sigma0, pi1, mu1, sigma1 = split_joint_gm_into_two_views(
            pis,
            mus,
            sigmas,
            input_dim=input_dim,
            output_dim=output_dim,
        )

        gw2_val = float(
            gw2(
                pi0,
                pi1,
                mu0,
                mu1,
                sigma0,
                sigma1,
                return_plan=False,
            )
        )

        wasserstein = float(np.sqrt(gw2_val))

        rows.append(
            {
                "i": i,
                "j": j,
                "model_id_i": item_i.get("model_id", i),
                "model_id_j": item_j.get("model_id", j),
                "n_pruned_i": item_i.get("n_pruned_model", np.nan),
                "n_pruned_j": item_j.get("n_pruned_model", np.nan),
                "rmse": rmse,
                "gw2": gw2_val,
                "dist": wasserstein,
                "wasserstein": wasserstein,
            }
        )

    return pd.DataFrame(rows)





def run_logits_resolution_sweep_vs_mee(
    population,
    input_dim,
    output_dim,
    n_pruned_soga,
    n_pruned_soga_sweep_iterations,
    input_gm=None,
    max_pairs=None,
    random_seed=0,
    error_tolerance=1e-4,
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
        results_k = _run_logits_pairwise_analysis(
            population=population,
            input_dim=input_dim,
            output_dim=output_dim,
            n_pruned_soga=int(k),
            pairs=pairs,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
        ).copy()

        results_k["K"] = int(k)
        results_k["absolute_error"] = np.abs(results_k["wasserstein"] - results_k["rmse"])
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
                "rmse",
                "absolute_error",
                "gw2",
                "dist",
            ]
        )

    results = pd.concat(sweep_frames, ignore_index=True)
    return results[[
        "K",
        "i",
        "j",
        "model_id_i",
        "model_id_j",
        "n_pruned_i",
        "n_pruned_j",
        "wasserstein",
        "rmse",
        "absolute_error",
        "gw2",
        "dist",
    ]]

def paired_output_rms_from_joint_gm(pis, mus, sigmas, input_dim, output_dim):
    y0 = slice(input_dim, input_dim + output_dim)
    y1 = slice(input_dim + output_dim, input_dim + 2 * output_dim)

    total = 0.0

    for pi, mu, Sigma in zip(pis, mus, sigmas):
        dm = mu[y0] - mu[y1]

        Sdiff = (
            Sigma[y0, y0]
            + Sigma[y1, y1]
            - Sigma[y0, y1]
            - Sigma[y1, y0]
        )

        total += pi * (float(dm @ dm) + float(np.trace(Sdiff)))

    return float(np.sqrt(max(total, 0.0)))



def run_surrogate_joint_gm_vs_rmse(
    population,
    input_dim,
    output_dim,
    n_pruned_soga,
    input_gm=None,
    max_pairs=None,
    random_seed=0,
    error_tolerance=1e-4,
    X_test=None,
    empirical_w2_samples=500,
):
    rows = []
    pairs = sample_pairs(len(population), max_pairs=max_pairs, random_seed=random_seed)
    if X_test is not None:
        # select a subset for empirical Wasserstein computation
        rng = np.random.default_rng(random_seed)

        n = min(empirical_w2_samples, len(X_test))
        empirical_idx = rng.choice(len(X_test), size=n, replace=False)

        X_empirical = np.asarray(X_test)[empirical_idx]
    for i, j in tqdm(pairs, desc="Processing pairs"):
        item_i = population[i]
        item_j = population[j]

        rmse = mc_rmse_from_pair(item_i, item_j)

        if "test_logits" in item_i and "test_logits" in item_j:
            test_rmse = test_rmse_from_pair(item_i, item_j)
        else:
            test_rmse = float("nan")
        if (
            X_test is not None
            and "test_logits" in item_i
            and "test_logits" in item_j
        ):
            empirical_w2 = empirical_joint_w2(
                X_empirical,
                np.asarray(item_i["test_logits"])[empirical_idx],
                np.asarray(item_j["test_logits"])[empirical_idx],
            )
        else:
            empirical_w2 = float("nan")
        # test-set disagreement (if predictions were stored in the population)
        # if "pred" in item_i and "pred" in item_j:
        #     test_disagreement = disagreement_rate(item_i["pred"], item_j["pred"])
        # else:
        #     test_disagreement = float("nan")
        if "mee" in item_i and "mee" in item_j:
            delta_mee = np.abs(item_i["mee"] - item_j["mee"])
        else:
            delta_mee = float("nan")
        pis, mus, sigmas = joint_gm_from_two_sklearn_relu_mlps(
            item_i["mlp"],
            item_j["mlp"],
            n_components=n_pruned_soga,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
        )
        paired_soga_rms = paired_output_rms_from_joint_gm(
            pis, mus, sigmas,
            input_dim=input_dim,
            output_dim=output_dim,
        )
        pi0, mu0, sigma0, pi1, mu1, sigma1 = split_joint_gm_into_two_views(
            pis,
            mus,
            sigmas,
            input_dim=input_dim,
            output_dim=output_dim,
        )
        expected_view_dim = input_dim + output_dim


        wstar, gw2_val, M = gw2(
            pi0,
            pi1,
            mu0,
            mu1,
            sigma0,
            sigma1,
            return_M=True,
        )

        
        M_input = gaussian_input_cost_matrix(
            mu0,
            mu1,
            sigma0,
            sigma1,
            input_dim=input_dim,
        )

        offdiag_mass, offdiag_cost = offdiag_mass_cost(
            wstar,
            M_input,
        )

        is_diag = offdiag_mass < 1e-6 #below this threshold we consider the plan effectively diagonal
        if is_diag:
            offdiag_mass = 0.0
            offdiag_cost = 0.0

        dist = float(np.sqrt(gw2_val))
        diag_cost = diagonal_plan_cost(pi0,pi1, M)
        diag_gain = max(0.0, float(diag_cost - gw2_val))

        diag_gain_rel = (
                diag_gain / diag_cost
                if diag_cost > 1e-12
                else 0.0
        )

        rows.append(
            {
                "i": i,
                "j": j,
                "model_id_i": item_i.get("model_id", i),
                "model_id_j": item_j.get("model_id", j),
                "n_pruned_i": item_i.get("n_pruned_model", np.nan),
                "n_pruned_j": item_j.get("n_pruned_model", np.nan),
                "rmse": rmse,
                "test_rmse": test_rmse,
                # "test_disagreement": test_disagreement,
                "gw2": gw2_val,
                "dist": dist,
                "is_diag": is_diag,
                "off_diag_mass": offdiag_mass,
                "cost_off_diag": offdiag_cost,
                "diagonal_gain": diag_gain if not is_diag else 0.0,
                "diagonal_gain_rel": diag_gain_rel if not is_diag else 0.0,
                "empirical_w2": empirical_w2,
                "delta_mee": delta_mee,
                "paired_soga_rms": paired_soga_rms,
            }
        )

    df = pd.DataFrame(rows)

    non_diag_mask = ~df["is_diag"]
    eps = 1e-12


    df = df.copy()

    # Old df["diagonal_gain"] is on the squared-cost scale:
    #     diagonal_gain = diagonal_gw2 - optimal_gw2, here just for reference
    optimal_gw2 = np.maximum(df["gw2"].to_numpy(dtype=float), 0.0)
    diagonal_gw2 = np.maximum(
        df["gw2"].to_numpy(dtype=float) + df["diagonal_gain"].to_numpy(dtype=float),
        0.0,
    )

    optimal_dist = np.sqrt(optimal_gw2)
    diagonal_dist = np.sqrt(diagonal_gw2)

    diagonal_gain_dist = diagonal_dist - optimal_dist

    diagonal_gain_dist_rel = np.where(
        diagonal_dist > eps,
        diagonal_gain_dist / diagonal_dist,
        0.0,
    )

    df["_diagonal_gain_dist"] = diagonal_gain_dist
    df["_diagonal_gain_dist_rel"] = diagonal_gain_dist_rel
    df["_diagonal_dist"] = diagonal_dist

    transp_summary = {
        "n_pairs": len(df),
        "diag_rate": float(df["is_diag"].mean()),
        "non_diag_rate": float(non_diag_mask.mean()),

        "avg_off_diag_mass": float(df["off_diag_mass"].mean()),
        "max_off_diag_mass": float(df["off_diag_mass"].max()),

        "avg_cost_off_diag": float(df["cost_off_diag"].mean()),
        "max_cost_off_diag": float(df["cost_off_diag"].max()),

        "avg_off_diag_mass_when_non_diag": (
            float(df.loc[non_diag_mask, "off_diag_mass"].mean())
            if non_diag_mask.any()
            else 0.0
        ),
        "avg_cost_off_diag_when_non_diag": (
            float(df.loc[non_diag_mask, "cost_off_diag"].mean())
            if non_diag_mask.any()
            else 0.0
        ),

        # Same names as before, but now on the distance/RMS scale.
        "avg_diagonal_gain": (
            float(df.loc[non_diag_mask, "_diagonal_gain_dist"].mean())
            if non_diag_mask.any()
            else 0.0
        ),
        "max_diagonal_gain": (
            float(df.loc[non_diag_mask, "_diagonal_gain_dist"].max())
            if non_diag_mask.any()
            else 0.0
        ),

        # Same names as before, but now relative distance/RMS gain.
        "avg_diagonal_gain_rel": (
            float(df.loc[non_diag_mask, "_diagonal_gain_dist_rel"].mean())
            if non_diag_mask.any()
            else 0.0
        ),
        "max_diagonal_gain_rel": (
            float(df.loc[non_diag_mask, "_diagonal_gain_dist_rel"].max())
            if non_diag_mask.any()
            else 0.0
        ),

        # Same name as before, but now global relative distance/RMS gain.
        "global_diag_gain_rel": (
            float(df["_diagonal_gain_dist"].sum() / df["_diagonal_dist"].sum())
            if df["_diagonal_dist"].sum() > eps
            else 0.0
        ),
    }


    transp_summary_df = pd.DataFrame([transp_summary])

    return df, transp_summary_df