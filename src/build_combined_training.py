import pandas as pd
from pathlib import Path

real = pd.read_parquet(
    "data/processed/real_train_option_a.parquet"
)

synthetic = pd.read_parquet(
    "data/processed/synthetic_tickets_final.parquet"
)

# Keep common columns.
columns = ["text", "label", "category", "source_type"]

real = real[columns].copy()
synthetic = synthetic[columns].copy()

# Combine training sources.
combined = pd.concat(
    [real, synthetic],
    ignore_index=True
)

# Reproducible shuffle.
combined = combined.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Validation checks.
assert len(real) == 922
assert len(synthetic) == 1949
assert len(combined) == 2871
assert combined["text"].is_unique
assert combined.isna().sum().sum() == 0

output = Path("data/processed/train_combined.parquet")
combined.to_parquet(output, index=False)

print("=" * 55)
print("COMBINED TRAINING DATASET CREATED")
print("=" * 55)

print("Total records:", len(combined))

print("\nSource distribution:")
print(combined["source_type"].value_counts())

print("\nCategory distribution:")
print(combined["category"].value_counts().sort_index())

print("\nColumns:", list(combined.columns))
print("\nSaved to:", output)
print("\nReal test dataset remains separate and untouched.")
