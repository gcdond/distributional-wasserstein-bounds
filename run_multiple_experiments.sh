#!/usr/bin/env bash


# Running all classification experiments with different datasets, architectures, and output modes and additional flags,
# including PCA and binary labels. It generates CSV files and latex tables for the results.
# Executions across seeds are run in parallel. You may wish to adjust the number of threads depending on your system.
# Interrupt the script with Ctrl+C to stop all running jobs. The script will wait for all jobs to finish before exiting.
# If an argument is not parsed, it will be loaded with its default value in configs/config.py
# To run regression experiments: replace output modes with "regression" and add the appropriate datasets, architectures, and components.
# To run a single experiment, you may instead use main_seeds.py directly with the appropriate arguments.


run_seeds() {
    local dataset="$1"
    local architecture="$2"
    local components="$3"
    local output_mode="$4"
    shift 4

    # Remaining arguments are optional dataset-specific flags,
    # such as --pca 50 or --binary True.
    local extra_args=("$@")

    local pids=()
    local seeds=()
    local interrupted=0
    local seed i status

    stop_seeds() {
        interrupted=1

        echo
        echo "Stopping all Python jobs..."

        if ((${#pids[@]} > 0)); then
            kill -TERM "${pids[@]}" 2>/dev/null
        fi
    }

    trap stop_seeds INT TERM

    for seed in {0..9}; do
        echo "=== Starting $dataset | $output_mode | seed $seed ==="

        env \
            OMP_NUM_THREADS=19 \
            OPENBLAS_NUM_THREADS=19 \
            MKL_NUM_THREADS=19 \
            NUMEXPR_NUM_THREADS=19 \
            VECLIB_MAXIMUM_THREADS=19 \
            BLIS_NUM_THREADS=19 \
            python main_seeds.py \
                --output_mode "$output_mode" \
                --seed "$seed" \
                --dataset "$dataset" \
                --components "$components" \
                --architecture "$architecture" \
                "${extra_args[@]}" &

        pids+=("$!")
        seeds+=("$seed")
    done

    for i in "${!pids[@]}"; do
        wait "${pids[$i]}"
        status=$?

        if ((interrupted)); then
            break
        elif ((status == 0)); then
            echo "Completed $dataset | $output_mode | seed ${seeds[$i]}"
        else
            echo "FAILED $dataset | $output_mode | seed ${seeds[$i]} | status $status"
        fi
    done

    if ((interrupted)); then
        kill -TERM "${pids[@]}" 2>/dev/null
        wait "${pids[@]}" 2>/dev/null

        echo "Runs stopped."

        trap - INT TERM
        return 130
    fi

    trap - INT TERM
}


run_all_classification() {
    local output_modes=(
        "logits"
        "hard_labels"
    )

    local datasets=(
        "iris"
        "wine"
        "pca_mnist"
        "binary_mnist"
        "mnist"
        "fmnist"
    )

    local output_mode
    local run_name
    local dataset
    local architecture
    local components
    local extra_args

    for output_mode in "${output_modes[@]}"; do

        echo
        echo "######################################"
        echo "OUTPUT MODE: $output_mode"
        echo "######################################"
        echo

        for run_name in "${datasets[@]}"; do
            extra_args=()

            case "$run_name" in
                iris)
                    dataset="iris"
                    architecture="(30,10)"
                    components=3
                    ;;

                wine)
                    dataset="wine"
                    architecture="(30,10)"
                    components=3
                    ;;

                pca_mnist)
                    dataset="mnist"
                    architecture="(90,45)"
                    components=8
                    extra_args=(--pca 50)
                    ;;

                binary_mnist)
                    dataset="mnist"
                    architecture="(30,10)"
                    components=8
                    extra_args=(--binary True)
                    ;;

                mnist)
                    dataset="mnist"
                    architecture="(300,100)"
                    components=8
                    ;;

                fmnist)
                    dataset="fmnist"
                    architecture="(300,100)"
                    components=8
                    ;;

                *)
                    echo "Unknown run configuration: $run_name"
                    return 1
                    ;;
            esac

            echo
            echo "======================================"
            echo "RUN:          $run_name"
            echo "DATASET:      $dataset"
            echo "OUTPUT MODE:  $output_mode"
            echo "ARCHITECTURE: $architecture"
            echo "COMPONENTS:   $components"

            if ((${#extra_args[@]} > 0)); then
                echo "EXTRA FLAGS:  ${extra_args[*]}"
            else
                echo "EXTRA FLAGS:  none"
            fi

            echo "======================================"
            echo

            run_seeds \
                "$dataset" \
                "$architecture" \
                "$components" \
                "$output_mode" \
                "${extra_args[@]}"

            status=$?

            if ((status != 0)); then
                echo "Execution interrupted or failed."
                return "$status"
            fi
        done
    done
}


run_all_classification

status=$?

if ((status == 0)); then
    python csv_processer.py
fi

unset -f run_all_classification
unset -f run_seeds
unset -f stop_seeds
