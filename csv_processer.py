from pathlib import Path

import pandas as pd
# import argparse
from utils.latex_summaries import main as generate_latex_summaries

# parser = argparse.ArgumentParser()
# parser.add_argument("--dataset", default="wine", help="dataset name (default: wine)")
# args = parser.parse_args()

# folder_path = Path(f"results/labels/{args.dataset}")
# process results to obtain paper latex tables
def main():
    CSV_PATHS = [
        Path("results/labels/iris"),
        Path("results/labels/wine"),
        Path("results/labels/mnist_PCA_50"),
        Path("results/labels/mnist_binary"),
        Path("results/labels/mnist"),
        Path("results/labels/fmnist"),
        Path("results/logits/wine"),
        Path("results/logits/iris"),
        Path("results/logits/mnist_binary"),
        Path("results/logits/mnist_PCA_50"),
        Path("results/logits/mnist"),
        Path("results/logits/fmnist"),
        Path("results/regression/california"),
        Path("results/regression/appliances_energy"),
        Path("results/regression/diabetes"),
        Path("results/regression/energy_efficiency"),
        Path("results/regression/superconductivity"),
        Path("results/regression/aids"),
    ]
    for folder_path in CSV_PATHS:
        output_path = folder_path / "aggregated_results.csv"

        max_columns = {
            "transport_max_diagonal_gain",
            "transport_max_diagonal_gain_rel_pct",

            # classification names
            "bound_violations_max_violation",
            "bound_violations_max_pct_violation",

            # regressionx names
            "bound_max_violation",
            "bound_max_pct_violation",
        }

        files = sorted(
            file
            for file in folder_path.glob("*.csv")
            if file != output_path
        )

        if not files:
            print(f"No seed CSV files found in {folder_path}")
            raise FileNotFoundError(f"No seed CSV files found in {folder_path}")

        frames = [pd.read_csv(file) for file in files]

        expected_columns = list(frames[0].columns)

        for file, frame in zip(files, frames):
            if list(frame.columns) != expected_columns:
                print(f"Different columns in {file}: {list(frame.columns)} vs {expected_columns}")
                raise ValueError(f"Different columns in {file}")
            

        df = pd.concat(frames, ignore_index=True)

        no_transport_violation = (
            pd.to_numeric(
                df["transport_non_diag_rate_pct"],
                errors="coerce",
            ) == 0
        )

        df.loc[
            no_transport_violation,
            [
                "transport_avg_diagonal_gain_rel_pct",
                "transport_max_diagonal_gain_rel_pct",
            ],
        ] = pd.NA

        aggregated = {
            "dataset": folder_path.name,
            "n_seeds": len(files),
        }

        for column in df.columns:
            values = pd.to_numeric(df[column], errors="coerce").dropna()

            if values.empty:
                if column in max_columns:
                    aggregated[f"{column}_max"] = pd.NA
                else:
                    aggregated[f"{column}_mean"] = pd.NA
                    aggregated[f"{column}_std"] = pd.NA
                continue
            if column in max_columns:
                aggregated[f"{column}_max"] = values.max()
            else:
                aggregated[f"{column}_mean"] = values.mean()
                aggregated[f"{column}_std"] = values.std(ddof=1)

        output = pd.DataFrame([aggregated])

        output.to_csv(
            output_path,
            index=False,
            float_format="%.6f",
        )

        print(f"Aggregated {len(files)} seed files")
        print(f"Saved to: {output_path}")


    generate_latex_summaries()

    
if __name__ == "__main__":
    main()