from pathlib import Path
import pandas as pd

# Run this script from the credit-card-fraud-detection project root.
dataset_path = Path("dataset/creditcard.csv")
output_dir = Path("sample_data")
output_dir.mkdir(exist_ok=True)

if not dataset_path.exists():
    raise FileNotFoundError(
        "Could not find dataset/creditcard.csv. "
        "Run this script from your project root."
    )

df = pd.read_csv(dataset_path)

required_columns = (
    ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
)
output_columns = required_columns + ["Class"]

missing = [column for column in required_columns if column not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing required columns: {missing}")

if "Class" not in df.columns:
    raise ValueError("Dataset must contain the Class column to select labelled examples.")

# Select real examples from the original dataset (including Class for evaluation).
legitimate = df.loc[df["Class"] == 0, output_columns].sample(
    n=10, random_state=42
)
fraudulent = df.loc[df["Class"] == 1, output_columns].sample(
    n=10, random_state=42
)

mixed = pd.concat(
    [
        df.loc[df["Class"] == 0, output_columns].sample(
            n=5, random_state=21
        ),
        df.loc[df["Class"] == 1, output_columns].sample(
            n=5, random_state=21
        ),
    ],
    ignore_index=True,
).sample(frac=1, random_state=42).reset_index(drop=True)

files = {
    "legitimate_transactions.csv": legitimate.reset_index(drop=True),
    "fraudulent_transactions.csv": fraudulent.reset_index(drop=True),
    "mixed_transactions.csv": mixed,
}

for filename, data in files.items():
    data.to_csv(output_dir / filename, index=False)
    print(f"Created {output_dir / filename} ({len(data)} rows)")

print("\nCSV files created successfully.")
print("Upload them from the sample_data folder in your Streamlit application.")
