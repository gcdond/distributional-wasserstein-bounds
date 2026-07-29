# experiments/population.py

import copy
import numpy as np

from sklearn.metrics import accuracy_score

from utils.pruning import make_random_pruned_model


def generate_pruned_population(
    base_mlp,
    n_models=10,
    random_seed=0,
    include_original=True,
    min_pruned=1,
    max_pruned=None,
    X_eval=None,
    y_eval=None,
    store_predictions=False,
    store_accuracy=False,
    output_mode=None
):
    """
    Generate original + randomly pruned models.

    Optional:
        store_predictions=True requires X_eval.
        store_accuracy=True requires X_eval and y_eval.
    """

    rng = np.random.default_rng(random_seed)
    population = []

    next_model_id = 0

    if include_original:
        item = {
            "model_id": next_model_id,
            "mlp": copy.deepcopy(base_mlp),
            "n_pruned_model": 0,
            "pruned_neurons": [],
        }

        _add_eval_fields(
            item=item,
            X_eval=X_eval,
            y_eval=y_eval,
            store_predictions=store_predictions,
            store_accuracy=store_accuracy,
            output_mode=output_mode
        )

        population.append(item)
        next_model_id += 1

    for _ in range(n_models):
        pruned_mlp, pruned_neurons = make_random_pruned_model(
            base_mlp=base_mlp,
            rng=rng,
            min_pruned=min_pruned,
            max_pruned=max_pruned,
        )

        item = {
            "model_id": next_model_id,
            "mlp": pruned_mlp,
            "n_pruned_model": len(pruned_neurons),
            "pruned_neurons": pruned_neurons,
        }

        _add_eval_fields(
            item=item,
            X_eval=X_eval,
            y_eval=y_eval,
            store_predictions=store_predictions,
            store_accuracy=store_accuracy,
            output_mode=output_mode
        )

        population.append(item)
        next_model_id += 1

    return population


def generate_population_from_config(base_mlp, population_config,output_mode, X_eval=None, y_eval=None, store_predictions=None, store_accuracy=None):
    mode = population_config.get("generation_mode", "random_neuron_pruning")

    if mode != "random_neuron_pruning":
        raise NotImplementedError(
            f"Population generation mode not implemented yet: {mode}"
        )

    # determine defaults for storing predictions/accuracy
    if store_predictions is None:
        store_predictions = X_eval is not None
    if store_accuracy is None: #store either accuracy or MEE
        store_accuracy = (X_eval is not None and y_eval is not None)

    return generate_pruned_population(
        base_mlp=base_mlp,
        n_models=population_config.get("n_models", 10),
        random_seed=population_config.get("random_seed", 0),
        include_original=population_config.get("include_original", True),
        min_pruned=population_config.get("min_pruned_neurons", 1),
        max_pruned=population_config.get("max_pruned_neurons", None),
        X_eval=X_eval,
        y_eval=y_eval,
        store_predictions=store_predictions,
        store_accuracy=store_accuracy,
        output_mode=output_mode,
    )


def _add_eval_fields(
    item,
    X_eval=None,
    y_eval=None,
    store_predictions=False,
    store_accuracy=False,
    output_mode=None
):
    if store_predictions:
        if X_eval is None:
            raise ValueError("X_eval is required when store_predictions=True")

        pred = item["mlp"].predict(X_eval)
        item["pred"] = pred
    if output_mode == "hard_labels":
        if store_accuracy:
            if X_eval is None or y_eval is None:
                raise ValueError("X_eval and y_eval are required when store_accuracy=True")

            if "pred" not in item:
                item["pred"] = item["mlp"].predict(X_eval)

            item["accuracy"] = accuracy_score(y_eval, item["pred"])
    elif output_mode == "regression":
        if store_accuracy: #not really storing accuracy but MEE
            if X_eval is None or y_eval is None:
                raise ValueError("X_eval and y_eval are required when store_accuracy=True")

            if "pred" not in item:
                item["pred"] = item["mlp"].predict(X_eval)
            target = np.asarray(y_eval)

            if pred.ndim == 1:
                pred = pred.reshape(-1, 1)
            if target.ndim == 1:
                target = target.reshape(-1, 1)

            assert pred.shape == target.shape, f"Shape mismatch: pred {pred.shape}, target {target.shape}"
            assert pred.shape[0] > pred.shape[1], f"Expected n_samples > n_outputs, got {pred.shape}"

            diff = pred - target
            item["mee"] = np.mean(np.linalg.norm(diff, axis=1))
