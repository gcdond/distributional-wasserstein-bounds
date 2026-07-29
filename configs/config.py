'''
Schematic instructions:

1. Choose the dataset in CONFIG["dataset"]:
   - "wine"
   - "breast_cancer"
   - "digits"

2. Choose the base neural network in CONFIG["model"]:
   - hidden_layer_sizes controls the architecture, e.g. (10,), (20,), (30, 10)
   - max_iter controls the number of training iterations
   - random_state controls the initialization
   - sort_first_hidden_layer_by_magnitude=True reorders first-layer neurons by magnitude

3. Choose how to generate the model population in CONFIG["population"]:
   - n_models is the number of randomly pruned models to create
   - include_original=True adds the unpruned base model as model 0
   - min_pruned_neurons and max_pruned_neurons control the pruning range
   - random_seed controls the random pruning reproducibility

4. Choose the SOGA approximation in CONFIG["soga"]:
   - n_pruned_soga is the mixture pruning budget used inside SOGA
   - output_mode="hard_labels" compares hard classification outputs
   - output_mode="logits" compares final linear outputs
   - output_mode="regression" compares regression outputs
   - distance_scale=0.5 keeps the current convention of returning GW2 / 2. This is actually because GW2_2 fast computes squared Wasserstein. To comopare to MEE,
   the correct comparison is to sqrt(GW2)

5. Choose the Monte Carlo comparison in CONFIG["mc"]:
   - n_samples controls how many X ~ N(0, I) samples are drawn. To be extended for arbitrary distributions...

6. Choose pairwise comparison settings in CONFIG["pairwise"]:
   - max_pairs=None compares all model pairs
   - max_pairs=K randomly evaluates only K pairs

7. Choose output behavior in CONFIG["output"]:
   - show_plots=True displays the diagnostic plots

Typical changes:
   - Change dataset:
       CONFIG["dataset"]["dataset"] = "digits"

   - Change architecture:
       CONFIG["model"]["hidden_layer_sizes"] = (30, 10)

   - Compare logits instead of hard labels:
       CONFIG["soga"]["output_mode"] = "logits"

   - Reduce runtime:
       CONFIG["population"]["n_models"] = 5
       CONFIG["pairwise"]["max_pairs"] = 10
       CONFIG["mc"]["n_samples"] = 5000
       CONFIG["soga"]["n_pruned_soga"] = 3
'''


# config.py

CONFIG = {
    "dataset": {
        "dataset": "fmnist",          # "wine", "breast_cancer", "digits", "mnist", "iris", "fmnist", "california"
        "test_size": 0.5,
        "random_state": 42,
        "PCA_components": None,  # Set to an integer to apply PCA and reduce dimensionality, if None no PCA is applied
        "binary_labels": False,  # Set to True to keep only two classes.
        "remove_ambiguous": False, # Set to True to remove ambiguous labels from the dataset. 
        "keep_quantile": 0.7, # If remove_ambiguous is True, this controls the quantile of most ambiguous samples to remove (between 0 and 1).
    },

    "model": {
        "hidden_layer_sizes": "(300,100)",
        "activation": "relu",
        "solver": "adam",
        "max_iter": 500,
        "random_state": 1,
        "sort_first_hidden_layer_by_magnitude": True,
    },

    "population": {
        "n_models": 19, #19,
        "generation_mode": "random_neuron_pruning",  # for now this is the only implemented mode

        # pruning settings (used when generation_mode == "random_neuron_pruning")
        "min_pruned_neurons": 1,
        "max_pruned_neurons": None,
        "random_seed": 0,
        "include_original": True,
    },

    "soga": {
        "n_pruned_soga": 8,
        "n_pruned_soga_sweep_iterations": None, # set to None to disable sweep and run single SOGA with n_pruned_soga
        "output_mode": "hard_labels",  # "logits" or "hard_labels" or "regression"
        "tmp_dir": "/tmp/output",
        "distance_scale": 0.5,
        "error_tolerance": 1e-5,
        # the following is unused if sweep is enabled (!)
        "n_components_tournament": None, # use for higher components in the tournament, unused if mode is logits
        # If True: estimate one Gaussian per training label (per-class normals).
        # If None: keep previous behavior (use numeric n_pruned_soga elsewhere).
        "gm_n_components": True,
    },

    "mc": {
        "n_samples": 1000000,
        "random_seed": 123,
    },

    "pairwise": {
        "max_pairs": None, # maximum number of pairs, if None, all pairs are compared
        "random_seed": 0,
    },

    "output": {
        "show_plots": True,
        "print_latex_summaries": True,
    },
    #ATTENTION: the following settings are only used for sensitivity analysis, and override the corresponding main settings for SOGA and GM when running sensitivity.py. They are ignored in main_seeds.py.
    "sensitivity": {
        "max_input_dim": 5,  # maximum input dimension to test for sensitivity (starting from 1; it affects the input gm)
        "n_ablations_input_dim": 5, # number of input dimensions ablations
        "max_n_sensitivity_tests":10,  # maximum number of SOGA components
        "n_ablations_soga": 10,  # number of SOGA ablations to run for sensitivity analysis (evenly spaced between 1 and max_n_sensitivity_tests)
    },
    "pair_diagnostics": {
        "enabled": True,
        "max_accuracy_diff": 0.03,
        "selection_metric": "rmse",
        "mc_column": "rmse",
        "wasserstein_column": "dist",
        "top_k": 1,
        "feature_indices": (0,1),
        "grid_size": 160,
    },
}
