
import numpy as np

from utils.Wasserstein_functions import GW2_fast
from utils.transport_plans import label_diag_checker, offdiag_mass_cost,diagonal_plan_cost


from soga_surrogate.joint_mlp_processing import joint_gm_from_two_sklearn_relu_mlps
from soga_surrogate.hard_labels_tournament import append_hard_labels_tournament_after_joint_mlp,append_binary_labels_after_joint_mlp
from soga_surrogate.relu_mlp_processing import marginalize_gm


def gw2_squared_between_mixtures(
    pi_a,
    mu_a,
    sigma_a,
    pi_b,
    mu_b,
    sigma_b,
    gw2_fn=GW2_fast,
):
    """
    Compute GW2 between two Gaussian mixtures.

    GW2_fast already returns a squared quantity.
    """
    pi_a = np.asarray(pi_a).reshape(-1)
    pi_b = np.asarray(pi_b).reshape(-1)

    mu_a = np.asarray(mu_a)
    mu_b = np.asarray(mu_b)

    sigma_a = np.asarray(sigma_a)
    sigma_b = np.asarray(sigma_b)

    K_a = pi_a.shape[0]
    K_b = pi_b.shape[0]

    d = mu_a.shape[1]

    if mu_b.shape[1] != d:
        raise ValueError(f"Dimension mismatch: {mu_a.shape[1]} != {mu_b.shape[1]}")

    wstar, dist_sq, M = gw2_fn(
        np.ravel(pi_a),
        np.ravel(pi_b),
        mu_a.reshape(K_a, d),
        mu_b.reshape(K_b, d),
        sigma_a.reshape(K_a, d, d),
        sigma_b.reshape(K_b, d, d),
        return_M=True
    )

    return wstar, dist_sq, M


def project_hard_label_joint_mixture(
    pis,
    mus,
    Sigmas,
    metadata,
):
    """
    Project joint hard-label GM:

        [x, hard_label_1, hard_label_2]

    into:

        Law(X, hard_label_1)
        Law(X, hard_label_2)
    """
    input_idx = metadata["input_idx"]
    label_1_idx = metadata["label_1_idx"]
    label_2_idx = metadata["label_2_idx"]

    keep_a = np.concatenate([input_idx, label_1_idx])
    keep_b = np.concatenate([input_idx, label_2_idx])

    pi_a, mu_a, sigma_a = marginalize_gm(
        pis,
        mus,
        Sigmas,
        keep_a,
    )

    pi_b, mu_b, sigma_b = marginalize_gm(
        pis,
        mus,
        Sigmas,
        keep_b,
    )

    return {
        "pi_a": pi_a,
        "mu_a": mu_a,
        "sigma_a": sigma_a,
        "pi_b": pi_b,
        "mu_b": mu_b,
        "sigma_b": sigma_b,
        "d": mu_a.shape[1],
    }

def project_input_mixture(
    pis,
    mus,
    Sigmas,
    metadata,
):
    """
    Project joint GM into the input distribution only.

    Returns:
        Law(X)
    """

    input_idx = metadata["input_idx"]

    pi, mu, sigma = marginalize_gm(
        pis,
        mus,
        Sigmas,
        input_idx,
    )

    return pi,mu,sigma
def wasserstein_distance_two_sklearn_mlps_hard_labels(
    mlp_a,
    mlp_b,
    n_components,
    input_gm=None,
    *,
    error_tolerance=1e-4,
    cov_threshold=1e-3,
    return_details=False,
    n_components_tournament=None,
    binary_labels=False
):
    """
    Jointly propagate two sklearn ReLU MLPs, apply hard-label tournaments,
    then compute GW2² between:

        Law(X, hard_label_a)
        Law(X, hard_label_b)

    Pipeline:

        1. joint GM propagation:
              [x, hidden_a, hidden_b, logits_a, logits_b]

        2. hard-label tournament:
              [x, hard_label_a, hard_label_b]

        3. projection:
              model A semantics = [x, hard_label_a]
              model B semantics = [x, hard_label_b]

        4. GW2² distance between the two projected GMs

        n_components_tournament: different n of components for tournament if specified
    """
    if n_components_tournament is None:
        n_components_tournament = n_components
    pis_joint, mus_joint, Sigmas_joint, joint_metadata = (
        joint_gm_from_two_sklearn_relu_mlps(
            mlp_1=mlp_a,
            mlp_2=mlp_b,
            n_components=n_components,
            input_gm=input_gm,
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
            return_metadata=True,
        )
    )
    if binary_labels:
        hard_label_fn = append_binary_labels_after_joint_mlp
    else:
        hard_label_fn = append_hard_labels_tournament_after_joint_mlp
    pis_hard, mus_hard, Sigmas_hard, hard_metadata = (
        hard_label_fn(
            pis=pis_joint,
            mus=mus_joint,
            Sigmas=Sigmas_joint,
            metadata=joint_metadata,
            n_components=n_components_tournament,
            error_tolerance=error_tolerance,
            cov_threshold=cov_threshold,
            keep_logits=False,
            return_metadata=True,
        )
    )

    projected = project_hard_label_joint_mixture(
        pis=pis_hard,
        mus=mus_hard,
        Sigmas=Sigmas_hard,
        metadata=hard_metadata,
    )
    # computing the transport plan and the distance
    
    wstar, dist_sq, M = gw2_squared_between_mixtures(
        projected["pi_a"],
        projected["mu_a"],
        projected["sigma_a"],
        projected["pi_b"],
        projected["mu_b"],
        projected["sigma_b"],
    )

    #is plan diagonal? let's verify.
    inp_pi,inp_mu,inp_sigma = project_input_mixture(
        pis=pis_hard,
        mus=mus_hard,
        Sigmas=Sigmas_hard,
        metadata=hard_metadata,
    )
    is_diag=label_diag_checker(inp_pi,inp_mu,inp_sigma)

    if is_diag==False:

        #nondiagonal transport plan. now we inspect the mass off diagonal and the corresponding cost
        offdiag_mass, offdiag_cost = offdiag_mass_cost(wstar, M)
        if offdiag_mass<1e-6: # below this threshold we consider the plan effectively diagonal
            is_diag=True
            offdiag_mass=0
            offdiag_cost=0

        else:
            diag_cost = diagonal_plan_cost(projected["pi_a"], projected["pi_b"], M)
            diag_gain = max(0.0, float(diag_cost - dist_sq))

            diag_gain_rel = (
                diag_gain / diag_cost
                if diag_cost > 1e-12
                else 0.0
            )
    else:
        offdiag_mass =0
        offdiag_cost=0

    if not return_details:
        return dist_sq, {
            "is_diag": is_diag,
            "off_diag_mass": offdiag_mass,
            "cost_off_diag": offdiag_cost,
            "diagonal_gain": diag_gain if not is_diag else 0.0,
            "diagonal_gain_rel": diag_gain_rel if not is_diag else 0.0,
        }

    return {
        "dist": dist_sq,
        "pis_joint": pis_joint,
        "mus_joint": mus_joint,
        "Sigmas_joint": Sigmas_joint,
        "joint_metadata": joint_metadata,
        "pis_hard": pis_hard,
        "mus_hard": mus_hard,
        "Sigmas_hard": Sigmas_hard,
        "hard_metadata": hard_metadata,
        **projected,
    }
    