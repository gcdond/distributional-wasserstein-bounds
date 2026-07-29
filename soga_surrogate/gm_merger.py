
import heapq
import numpy as np


def gm_merger(pis, mus, Sigmas, n_components, threshold=0.0001, prob_tol=1e-6): #threshold
    """
    Merge a Gaussian mixture into at most n_components using a
    closest-pair criterion.

    It keeps full covariances and uses:
    - one dense covariance update per merge,
    - lazy heap deletion with version stamps,
    - heapify for initial pair costs,
    """
    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    Sigmas = np.asarray(Sigmas, dtype=float)

    if n_components < 1:
        raise ValueError("n_components must be >= 1.")

    if pis.ndim != 1:
        raise ValueError("pis must be one-dimensional.")

    if mus.ndim != 2:
        raise ValueError("mus must have shape (K, d).")

    if Sigmas.ndim != 3:
        raise ValueError("Sigmas must have shape (K, d, d).")

    if pis.shape[0] != mus.shape[0] or pis.shape[0] != Sigmas.shape[0]:
        raise ValueError("pis, mus, and Sigmas must have the same length.")

    if threshold is None:
        threshold = 0.0

    if prob_tol is None:
        prob_tol = 0.0

    if not (0.0 <= threshold < 1.0):
        raise ValueError("threshold must be in [0.0, 1.0).")

    if prob_tol < 0.0:
        raise ValueError("prob_tol must be >= 0.0.")

    K, d = mus.shape

    if Sigmas.shape[1:] != (d, d):
        raise ValueError("Sigmas must have shape (K, d, d).")

    # Drop tiny-weight components.
    keep = pis > prob_tol
    if not np.any(keep):
        keep = np.zeros_like(pis, dtype=bool)
        keep[int(np.argmax(pis))] = True

    pis = pis[keep]
    mus = mus[keep]
    Sigmas = Sigmas[keep]

    if pis.shape[0] == 0:
        raise ValueError("All mixture weights are zero.")

    pis = pis / pis.sum()

    # Array-backed component store.
    pis_list = [float(x) for x in pis]
    mus_list = [mus[i].copy() for i in range(mus.shape[0])]
    Sigmas_list = [Sigmas[i].copy() for i in range(Sigmas.shape[0])]

    active_ids = list(range(len(pis_list)))
    pos = list(range(len(pis_list)))       # comp_id -> position in active_ids
    alive = [True] * len(pis_list)
    versions = [0] * len(pis_list)

    def deactivate(comp_id):
        idx = pos[comp_id]
        last_id = active_ids[-1]
        active_ids[idx] = last_id
        pos[last_id] = idx
        active_ids.pop()

        alive[comp_id] = False
        versions[comp_id] += 1

    def activate_new(pi_new, mu_new, Sigma_new):
        new_id = len(pis_list)

        pis_list.append(float(pi_new))
        mus_list.append(mu_new)
        Sigmas_list.append(Sigma_new)

        alive.append(True)
        versions.append(0)
        pos.append(len(active_ids))
        active_ids.append(new_id)

        return new_id

    def merge_values(pi_i, mu_i, Sigma_i, pi_j, mu_j, Sigma_j):
        pi_new = pi_i + pi_j
        alpha_i = pi_i / pi_new
        alpha_j = pi_j / pi_new

        mu_new = alpha_i * mu_i + alpha_j * mu_j

        delta = mu_i - mu_j

        Sigma_new = np.empty_like(Sigma_i)
        np.multiply(Sigma_i, alpha_i, out=Sigma_new)
        Sigma_new += alpha_j * Sigma_j
        Sigma_new += (alpha_i * alpha_j) * np.outer(delta, delta)

        return pi_new, mu_new, Sigma_new

    def merge_component_ids(i, j):
        pi_new, mu_new, Sigma_new = merge_values(
            pis_list[i], mus_list[i], Sigmas_list[i],
            pis_list[j], mus_list[j], Sigmas_list[j],
        )

        deactivate(i)
        deactivate(j)

        return activate_new(pi_new, mu_new, Sigma_new)

    def pair_cost_values(pi_i, mu_i, pi_j, mu_j):
        pi_sum = pi_i + pi_j
        weight_factor = pi_i * pi_j / pi_sum
        diff = mu_i - mu_j
        return weight_factor * float(diff @ diff)

    # Threshold handling: merge sub-threshold components until at most one remains.
    if threshold > 0.0:
        while True:
            small_ids = [cid for cid in active_ids if pis_list[cid] < threshold]

            if len(small_ids) <= 1:
                break

            if len(small_ids) == 2:
                i, j = small_ids[0], small_ids[1]
            else:
                small_ids.sort(key=lambda cid: pis_list[cid])
                i, j = small_ids[0], small_ids[1]

            merge_component_ids(i, j)

    if len(active_ids) <= n_components:
        final_ids = sorted(active_ids)
        pis_out = np.array([pis_list[i] for i in final_ids], dtype=float)
        mus_out = np.stack([mus_list[i] for i in final_ids], axis=0)
        Sigmas_out = np.stack([Sigmas_list[i] for i in final_ids], axis=0)
        pis_out = pis_out / pis_out.sum()
        return pis_out, mus_out, Sigmas_out

    # Heap initialization: build all pair costs once, then heapify.
    heap = []
    for a in range(len(active_ids) - 1):
        i = active_ids[a]
        for b in range(a + 1, len(active_ids)):
            j = active_ids[b]
            heap.append(
                (
                    pair_cost_values(pis_list[i], mus_list[i], pis_list[j], mus_list[j]),
                    i,
                    j,
                    versions[i],
                    versions[j],
                )
            )
    heapq.heapify(heap)

    while len(active_ids) > n_components:
        while heap:
            _, i, j, vi, vj = heapq.heappop(heap)
            if alive[i] and alive[j] and versions[i] == vi and versions[j] == vj:
                break
        else:
            raise RuntimeError("Heap was exhausted before reaching n_components.")

        pi_new, mu_new, Sigma_new = merge_values(
            pis_list[i], mus_list[i], Sigmas_list[i],
            pis_list[j], mus_list[j], Sigmas_list[j],
        )

        deactivate(i)
        deactivate(j)
        new_id = activate_new(pi_new, mu_new, Sigma_new)

        for old_id in active_ids[:-1]:  # exclude the newly added component
            heapq.heappush(
                heap,
                (
                    pair_cost_values(
                        pis_list[new_id], mus_list[new_id],
                        pis_list[old_id], mus_list[old_id],
                    ),
                    new_id,
                    old_id,
                    versions[new_id],
                    versions[old_id],
                ),
            )

    final_ids = sorted(active_ids)
    pis_out = np.array([pis_list[i] for i in final_ids], dtype=float)
    mus_out = np.stack([mus_list[i] for i in final_ids], axis=0)
    Sigmas_out = np.stack([Sigmas_list[i] for i in final_ids], axis=0)

    pis_out = pis_out / pis_out.sum()
    return pis_out, mus_out, Sigmas_out

