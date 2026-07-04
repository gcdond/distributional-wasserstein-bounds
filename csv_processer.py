

from pathlib import Path

import pandas as pd


folder_path = Path("results/labels/wine")

files = sorted(folder_path.glob("*.csv"))

if not files:
    raise FileNotFoundError(f"No CSV files found in {folder_path}")

df = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True,
)

aggregated = {}

for column in df.columns:
    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if values.empty:
        continue

    if any(
        term in column
        for term in ("pearson", "spearman", "corr", "slope")
    ):
        aggregated[f"{column}_median"] = values.median()
        aggregated[f"{column}_q1"] = values.quantile(0.25)
        aggregated[f"{column}_q3"] = values.quantile(0.75)

    else:
        aggregated[f"{column}_mean"] = values.mean()
        aggregated[f"{column}_std"] = values.std(ddof=1)

output = pd.DataFrame([aggregated])

output.to_csv(
    folder_path / "aggregated_results.csv",
    index=False,
)