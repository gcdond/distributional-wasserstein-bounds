

from __future__ import annotations

import math
import os
import time

import numpy as np
from scipy.special import log_ndtr, logsumexp


_TRACE = os.getenv("SOGA_SURROGATE_TRACE", "").lower() in {"1", "true", "yes"}

_TRACE_STATS = {
    "zero_support": 0.0,
    "trunc_coeffs": 0.0,
    "branch_write": 0.0,
    "embed_branch": 0.0,
}


def _trace(msg):
    if _TRACE:
        print(msg, flush=True)


def _trace_add(key, dt):
    if _TRACE:
        _TRACE_STATS[key] = _TRACE_STATS.get(key, 0.0) + dt


def trace_snapshot():
    return dict(_TRACE_STATS)


def trace_reset():
    for key in _TRACE_STATS:
        _TRACE_STATS[key] = 0.0


def _log_standard_normal_pdf(x: float) -> float:
    return -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)


def _reduce_zero_weight_support(b_idx, w):
    """
    Exact simplification:

        w^T B + a

    does not depend on entries with w_i == 0.

    Notice this is not a covariance approximation. The covariance may remain fully dense.
    """
    b_idx = np.asarray(b_idx, dtype=int)
    w = np.asarray(w, dtype=np.float64)

    if b_idx.shape[0] != w.shape[0]:
        raise ValueError(
            f"b_idx and w must have the same length. "
            f"Got len(b_idx)={b_idx.shape[0]}, len(w)={w.shape[0]}."
        )

    if w.size == 0:
        return b_idx, w

    nz = w != 0.0

    if np.all(nz):
        return b_idx, w

    return b_idx[nz], w[nz]


def _ordered_contiguous_slice(idx: np.ndarray):
    """
    Return slice(start, stop) if idx is exactly contiguous and ordered.

    This avoids advanced-indexing copies in the common case.
    """
    if idx.size == 0:
        return slice(0, 0)

    start = int(idx[0])
    stop = start + idx.size

    if np.array_equal(idx, np.arange(start, stop)):
        return slice(start, stop)

    return None


def _indexed_mu_dot(mu, b_idx, w) -> float:
    if b_idx.size == 0:
        return 0.0

    sl = _ordered_contiguous_slice(b_idx)

    if sl is not None:
        return float(w @ mu[sl])

    return float(w @ mu[b_idx])


def _indexed_cov_dot(Sigma, b_idx, w):
    """
    Compute:

        g = Sigma[:, b_idx] @ w

    where g = Cov(X, w^T B).

    Sigma is stored as float32, but this result is computed in float64
    because it controls probabilities and truncation coefficients.
    """
    n = Sigma.shape[0]

    if b_idx.size == 0:
        return np.zeros(n, dtype=np.float64)

    sl = _ordered_contiguous_slice(b_idx)

    if sl is not None:
        return Sigma[:, sl] @ w

    return Sigma[:, b_idx] @ w


def _symmetrize_inplace(A):
    A[:] = 0.5 * (A + A.T)
    return A


def _subtract_rank1_inplace_float32(A, g, scale, *, low_memory_rank1=False):
    """
    A <- A - scale * g g^T

    A is float32.

    By default this uses a float32 dense outer product. This is usually faster.

    If low_memory_rank1=True, it avoids allocating the full temporary outer
    product, but may be slower.
    """
    if scale == 0.0:
        return A

    g32 = np.asarray(g, dtype=np.float32)
    scale32 = np.float32(scale)

    if low_memory_rank1:
        scaled_g = scale32 * g32

        for i in range(A.shape[0]):
            A[i, :] -= scaled_g[i] * g32
    else:
        A -= scale32 * np.outer(g32, g32)

    return A


def _write_inactive_identity(
    *,
    log_pi,
    mu,
    Sigma,
    pis_log_out,
    mus_out,
    Sigmas_out,
    out_pos,
):
    """
    Lower branch treated as certain:

        y = 0

    Existing variables are unchanged.
    """
    n = mu.shape[0]

    pis_log_out[out_pos] = log_pi

    mu_out = mus_out[out_pos]
    Sigma_out = Sigmas_out[out_pos]

    mu_out[:n] = mu
    mu_out[n] = 0.0

    Sigma_out[:n, :n] = Sigma
    Sigma_out[:n, n] = 0.0
    Sigma_out[n, :n] = 0.0
    Sigma_out[n, n] = 0.0

    return out_pos + 1


def _write_active_linear(
    *,
    log_pi,
    mu,
    Sigma,
    base_mu_y,
    g,
    s2,
    pis_log_out,
    mus_out,
    Sigmas_out,
    out_pos,
):
    """
    Upper branch treated as certain:

        y = w^T B + a

    This is linear Gaussian propagation.
    """
    n = mu.shape[0]

    pis_log_out[out_pos] = log_pi

    mu_out = mus_out[out_pos]
    Sigma_out = Sigmas_out[out_pos]

    mu_out[:n] = mu
    mu_out[n] = base_mu_y

    Sigma_out[:n, :n] = Sigma
    Sigma_out[:n, n] = np.asarray(g, dtype=np.float32)
    Sigma_out[n, :n] = np.asarray(g, dtype=np.float32)
    Sigma_out[n, n] = np.float32(s2)

    return out_pos + 1


def _write_truncated_branch(
    *,
    log_pi,
    mu,
    Sigma,
    g,
    s,
    lam,
    scale,
    sign,
    active_output,
    base_mu_y,
    output_factor,
    s2,
    pis_log_out,
    mus_out,
    Sigmas_out,
    out_pos,
    symmetrize_branches=False,
    low_memory_rank1=False,
):
    """
    Write one truncated branch directly into the final output arrays.

    For upper:
        sign = +1
        active_output = True

    For lower:
        sign = -1
        active_output = False
    """
    n = mu.shape[0]

    pis_log_out[out_pos] = log_pi

    mu_out = mus_out[out_pos]
    Sigma_out = Sigmas_out[out_pos]

    # Mean of existing variables.
    mu_out[:n] = mu
    mu_out[:n] += sign * (lam / s) * g

    # Covariance of existing variables.
    top_left = Sigma_out[:n, :n]
    top_left[:, :] = Sigma

    _subtract_rank1_inplace_float32(
        top_left,
        g,
        scale,
        low_memory_rank1=low_memory_rank1,
    )

    if symmetrize_branches:
        _symmetrize_inplace(top_left)

    if active_output:
        # y = w^T B + a on the active branch.
        mu_out[n] = base_mu_y + sign * s * lam

        cov_xy = np.asarray(g * output_factor, dtype=np.float32)
        var_y = np.float32(s2 * output_factor)

        Sigma_out[:n, n] = cov_xy
        Sigma_out[n, :n] = cov_xy
        Sigma_out[n, n] = var_y

    else:
        # y = 0 on the inactive branch.
        mu_out[n] = 0.0

        Sigma_out[:n, n] = 0.0
        Sigma_out[n, :n] = 0.0
        Sigma_out[n, n] = 0.0

    return out_pos + 1


def _write_component_split_full(
    *,
    log_pi,
    mu,
    Sigma,
    b_idx,
    w,
    a,
    pis_log_out,
    mus_out,
    Sigmas_out,
    out_pos,
    error_tolerance=1e-4,
    var_tol=1e-14,
    symmetrize_branches=False,
    low_memory_rank1=False,
):
    """
    Dense full-covariance split of one Gaussian component.

    Writes 1 or 2 output branches directly into the already allocated arrays.

    Branch condition:

        upper: w^T B + a > 0
        lower: w^T B + a < 0

    Covariances are stored as float32.
    """
    if error_tolerance <= 0.0:
        log_tol = -math.inf
    else:
        log_tol = math.log(error_tolerance)

    if _TRACE:
        t0 = time.perf_counter()

    # z = w^T B + a
    w_mu = _indexed_mu_dot(mu, b_idx, w)
    base_mu_y = w_mu + a

    # g = Cov(X, w^T B)
    g = _indexed_cov_dot(Sigma, b_idx, w)

    # s2 = Var(w^T B)
    if b_idx.size == 0:
        s2 = 0.0
    else:
        s2 = float(w @ g[b_idx])

    if _TRACE:
        _trace_add("trunc_coeffs", time.perf_counter() - t0)

    # Degenerate projection.
    # Equality goes to the inactive branch, consistently with the previous
    # branch-pruning behavior.
    if s2 <= var_tol:
        if base_mu_y > 0.0:
            return _write_active_linear(
                log_pi=log_pi,
                mu=mu,
                Sigma=Sigma,
                base_mu_y=base_mu_y,
                g=g,
                s2=max(s2, 0.0),
                pis_log_out=pis_log_out,
                mus_out=mus_out,
                Sigmas_out=Sigmas_out,
                out_pos=out_pos,
            )

        return _write_inactive_identity(
            log_pi=log_pi,
            mu=mu,
            Sigma=Sigma,
            pis_log_out=pis_log_out,
            mus_out=mus_out,
            Sigmas_out=Sigmas_out,
            out_pos=out_pos,
        )

    s = math.sqrt(s2)

    # Condition:
    #   w^T B + a > 0
    alpha = (-a - w_mu) / s

    log_phi = _log_standard_normal_pdf(alpha)

    log_prob_upper = float(log_ndtr(-alpha))
    log_prob_lower = float(log_ndtr(alpha))

    # Negligible upper branch:
    # all mass assigned to lower branch, y = 0.
    if (not math.isfinite(log_prob_upper)) or log_prob_upper < log_tol:
        return _write_inactive_identity(
            log_pi=log_pi,
            mu=mu,
            Sigma=Sigma,
            pis_log_out=pis_log_out,
            mus_out=mus_out,
            Sigmas_out=Sigmas_out,
            out_pos=out_pos,
        )

    # Negligible lower branch:
    # all mass assigned to upper branch, y = w^T B + a.
    if (not math.isfinite(log_prob_lower)) or log_prob_lower < log_tol:
        return _write_active_linear(
            log_pi=log_pi,
            mu=mu,
            Sigma=Sigma,
            base_mu_y=base_mu_y,
            g=g,
            s2=s2,
            pis_log_out=pis_log_out,
            mus_out=mus_out,
            Sigmas_out=Sigmas_out,
            out_pos=out_pos,
        )

    lam_upper = math.exp(log_phi - log_prob_upper)
    lam_lower = math.exp(log_phi - log_prob_lower)

    scale_upper = lam_upper * (lam_upper - alpha) / s2
    scale_lower = lam_lower * (lam_lower + alpha) / s2

    output_factor_upper = 1.0 - lam_upper * (lam_upper - alpha)
    output_factor_lower = 1.0 - lam_lower * (lam_lower + alpha)

    if _TRACE:
        t0 = time.perf_counter()

    out_pos = _write_truncated_branch(
        log_pi=log_pi + log_prob_upper,
        mu=mu,
        Sigma=Sigma,
        g=g,
        s=s,
        lam=lam_upper,
        scale=scale_upper,
        sign=+1.0,
        active_output=True,
        base_mu_y=base_mu_y,
        output_factor=output_factor_upper,
        s2=s2,
        pis_log_out=pis_log_out,
        mus_out=mus_out,
        Sigmas_out=Sigmas_out,
        out_pos=out_pos,
        symmetrize_branches=symmetrize_branches,
        low_memory_rank1=low_memory_rank1,
    )

    out_pos = _write_truncated_branch(
        log_pi=log_pi + log_prob_lower,
        mu=mu,
        Sigma=Sigma,
        g=g,
        s=s,
        lam=lam_lower,
        scale=scale_lower,
        sign=-1.0,
        active_output=False,
        base_mu_y=base_mu_y,
        output_factor=output_factor_lower,
        s2=s2,
        pis_log_out=pis_log_out,
        mus_out=mus_out,
        Sigmas_out=Sigmas_out,
        out_pos=out_pos,
        symmetrize_branches=symmetrize_branches,
        low_memory_rank1=low_memory_rank1,
    )

    if _TRACE:
        _trace_add("branch_write", time.perf_counter() - t0)

    return out_pos


def _select_active_indices(b_idx, Sigma, cov_threshold):
    """
    Optional approximation path.

    If cov_threshold is None, the exact full dense update is used.

    If cov_threshold is provided, only variables sufficiently correlated with
    b_idx are actively updated and the rest is frozen.
    """
    if cov_threshold is None:
        return None

    if cov_threshold < 0.0:
        raise ValueError("cov_threshold must be >= 0.")

    if b_idx.size == 0:
        return None

    connected = np.any(np.abs(Sigma[:, b_idx]) > cov_threshold, axis=1)
    active_idx = np.flatnonzero(connected)
    active_idx = np.unique(np.concatenate([active_idx, b_idx]))

    return active_idx


def _write_component_split_with_cov_threshold(
    *,
    log_pi,
    mu,
    Sigma,
    b_idx,
    w,
    a,
    active_idx,
    pis_log_out,
    mus_out,
    Sigmas_out,
    out_pos,
    error_tolerance=1e-4,
    symmetrize_branches=False,
    low_memory_rank1=False,
):
    """
    Compatibility path for cov_threshold != None.

    This preserves the previous idea:
    - update only the active subblock;
    - embed the active update back into the full covariance matrix.

    This is not the main optimized path.
    """
    if _TRACE:
        t0 = time.perf_counter()

    n = mu.shape[0]
    n_active = active_idx.shape[0]

    index_map = {idx: pos for pos, idx in enumerate(active_idx)}
    b_idx_local = np.asarray([index_map[idx] for idx in b_idx], dtype=int)

    mu_active = mu[active_idx]
    Sigma_active = Sigma[np.ix_(active_idx, active_idx)]

    # Local temporary buffers are small if cov_threshold is effective.
    local_pis_log = np.empty(2, dtype=np.float64)
    local_mus = np.empty((2, n_active + 1), dtype=np.float64)
    local_Sigmas = np.empty((2, n_active + 1, n_active + 1), dtype=np.float32)

    local_out = _write_component_split_full(
        log_pi=0.0,
        mu=mu_active,
        Sigma=Sigma_active,
        b_idx=b_idx_local,
        w=w,
        a=a,
        pis_log_out=local_pis_log,
        mus_out=local_mus,
        Sigmas_out=local_Sigmas,
        out_pos=0,
        error_tolerance=error_tolerance,
        symmetrize_branches=symmetrize_branches,
        low_memory_rank1=low_memory_rank1,
    )

    for j in range(local_out):
        pis_log_out[out_pos] = log_pi + local_pis_log[j]

        mu_out = mus_out[out_pos]
        Sigma_out = Sigmas_out[out_pos]

        mu_out[:n] = mu
        mu_out[active_idx] = local_mus[j, :n_active]
        mu_out[n] = local_mus[j, n_active]

        Sigma_out[:n, :n] = Sigma
        Sigma_out[:n, n] = 0.0
        Sigma_out[n, :n] = 0.0
        Sigma_out[n, n] = 0.0

        Sigma_out[np.ix_(active_idx, active_idx)] = local_Sigmas[
            j,
            :n_active,
            :n_active,
        ]

        Sigma_out[active_idx, n] = local_Sigmas[j, :n_active, n_active]
        Sigma_out[n, active_idx] = local_Sigmas[j, n_active, :n_active]
        Sigma_out[n, n] = local_Sigmas[j, n_active, n_active]

        out_pos += 1

    if _TRACE:
        _trace_add("embed_branch", time.perf_counter() - t0)

    return out_pos


def split_gaussian_mixture_truncation(
    pis,
    mus,
    Sigmas,
    b_idx,
    w,
    a,
    *,
    error_tolerance=1e-4,
    cov_threshold=None,
    low_memory_rank1=False,
    symmetrize_branches=False,
):
    """
    Split each component of a Gaussian mixture using the half-space:

        upper branch: w^T B + a > 0
        lower branch: w^T B + a < 0

    Dense covariance structure is preserved.

    Important implementation choices
    --------------------------------
    1. Covariances are stored and returned as float32.
    2. Means and probabilities are kept as float64.
    3. Variables with exactly zero coefficient in w are removed from the
       truncation computation.
    4. Branches are written directly into the output arrays.
    """

    pis = np.asarray(pis, dtype=np.float64)
    mus = np.asarray(mus, dtype=np.float64)

    # Requested change: covariance storage/output in float32.
    Sigmas = np.asarray(Sigmas, dtype=np.float32)

    b_idx = np.asarray(b_idx, dtype=int)
    w = np.asarray(w, dtype=np.float64)

    if _TRACE:
        trace_reset()
        total_start = time.perf_counter()
        t0 = time.perf_counter()

    # Requested change: exact zero-weight reduction.
    b_idx, w = _reduce_zero_weight_support(b_idx, w)

    if _TRACE:
        _trace_add("zero_support", time.perf_counter() - t0)

    n_components = pis.shape[0]

    if n_components == 0:
        raise RuntimeError("Empty mixture passed to split_gaussian_mixture_truncation.")

    d = mus.shape[1]
    d_new = d + 1
    max_out = 2 * n_components

    log_pis = np.full(n_components, -np.inf, dtype=np.float64)
    pos_mask = pis > 0.0
    log_pis[pos_mask] = np.log(pis[pos_mask])

    # Preallocate maximum possible output.
    pis_log_out = np.empty(max_out, dtype=np.float64)
    mus_out = np.empty((max_out, d_new), dtype=np.float64)
    Sigmas_out = np.empty((max_out, d_new, d_new), dtype=np.float32)

    out_pos = 0

    for k in range(n_components):
        if pis[k] <= 0.0:
            continue

        mu_k = mus[k]
        Sigma_k = Sigmas[k]
        log_pi_k = log_pis[k]

        active_idx = _select_active_indices(b_idx, Sigma_k, cov_threshold)

        if active_idx is None or active_idx.size == d:
            out_pos = _write_component_split_full(
                log_pi=log_pi_k,
                mu=mu_k,
                Sigma=Sigma_k,
                b_idx=b_idx,
                w=w,
                a=a,
                pis_log_out=pis_log_out,
                mus_out=mus_out,
                Sigmas_out=Sigmas_out,
                out_pos=out_pos,
                error_tolerance=error_tolerance,
                symmetrize_branches=symmetrize_branches,
                low_memory_rank1=low_memory_rank1,
            )
        else:
            out_pos = _write_component_split_with_cov_threshold(
                log_pi=log_pi_k,
                mu=mu_k,
                Sigma=Sigma_k,
                b_idx=b_idx,
                w=w,
                a=a,
                active_idx=active_idx,
                pis_log_out=pis_log_out,
                mus_out=mus_out,
                Sigmas_out=Sigmas_out,
                out_pos=out_pos,
                error_tolerance=error_tolerance,
                symmetrize_branches=symmetrize_branches,
                low_memory_rank1=low_memory_rank1,
            )

    if out_pos == 0:
        raise RuntimeError("All mixture branches vanished during truncation.")

    pis_log_used = pis_log_out[:out_pos]

    log_total = logsumexp(pis_log_used)
    pis_new = np.exp(pis_log_used - log_total)

    if out_pos == max_out:
        mus_new = mus_out
        Sigmas_new = Sigmas_out
    else:
        mus_new = mus_out[:out_pos].copy()
        Sigmas_new = Sigmas_out[:out_pos].copy()

    if _TRACE:
        stats = trace_snapshot()
        total_time = time.perf_counter() - total_start

        _trace(
            "[soga_surrogate] split_gaussian_mixture_truncation "
            f"K_in={n_components} K_out={pis_new.shape[0]} d={d} "
            f"zero_support={stats.get('zero_support', 0.0):.3f}s "
            f"trunc_coeffs={stats.get('trunc_coeffs', 0.0):.3f}s "
            f"branch_write={stats.get('branch_write', 0.0):.3f}s "
            f"embed_branch={stats.get('embed_branch', 0.0):.3f}s "
            f"total={total_time:.3f}s"
        )

    return pis_new, mus_new, Sigmas_new