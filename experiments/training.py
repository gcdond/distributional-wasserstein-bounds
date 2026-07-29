# experiments/training.py

from sklearn.neural_network import MLPClassifier,MLPRegressor

from utils.pruning import sort_first_hidden_layer_by_magnitude
import ast


def train_mlp_classifier(X_train, y_train, model_config):

    mlp = MLPClassifier(
        hidden_layer_sizes=ast.literal_eval(model_config.get("hidden_layer_sizes", (10,))),
        activation=model_config.get("activation", "relu"),
        solver=model_config.get("solver", "adam"),
        learning_rate_init=model_config.get("learning_rate_init", 0.001),
        alpha=model_config.get("alpha", 0.0001),
        batch_size=model_config.get("batch_size", "auto"),
        max_iter=model_config.get("max_iter", 500),
        random_state=model_config.get("random_state", 42),
    )

    mlp.fit(X_train, y_train)

    if model_config.get("sort_first_hidden_layer_by_magnitude", False):
        mlp, _ = sort_first_hidden_layer_by_magnitude(mlp)

    return mlp

def train_mlp_regressor(X_train, y_train, model_config):
    mlp = MLPRegressor(
        hidden_layer_sizes=model_config.get("hidden_layer_sizes", (10,)),
        activation=model_config.get("activation", "relu"),
        solver=model_config.get("solver", "adam"),
        learning_rate_init=model_config.get("learning_rate_init", 0.001),
        alpha=model_config.get("alpha", 0.0001),
        batch_size=model_config.get("batch_size", "auto"),
        max_iter=model_config.get("max_iter", 500),
        random_state=model_config.get("random_state", 42),
    )
    y_fit = y_train.ravel() if y_train.ndim == 2 and y_train.shape[1] == 1 else y_train
    mlp.fit(X_train, y_fit)
    if model_config.get("sort_first_hidden_layer_by_magnitude", False):
        mlp, _ = sort_first_hidden_layer_by_magnitude(mlp)

    return mlp


def train_mlp(X_train, y_train, model_config, output_mode):
    if output_mode=="logits" or output_mode=="hard_labels":
        mlp = train_mlp_classifier(X_train, y_train, model_config)
    elif output_mode=="regression":
        mlp=train_mlp_regressor(X_train, y_train, model_config)
    else:
        raise ValueError(f"Unsupported output_mode: {output_mode}")
    return mlp