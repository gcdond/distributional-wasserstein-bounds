# experiments/training.py

from sklearn.neural_network import MLPClassifier

from utils.pruning import sort_first_hidden_layer_by_magnitude


def train_mlp_classifier(X_train, y_train, model_config):
    mlp = MLPClassifier(
        hidden_layer_sizes=model_config.get("hidden_layer_sizes", (10,)),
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