import pandas as pd
from pathlib import Path

folder = Path("data/synthetic")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

files = [
    "support_tickets_AD_batch1.parquet",
    "support_tickets_AD_batch2.parquet",
    "support_tickets_AD_batch3.parquet",
    "support_tickets_AD_batch4.parquet",
    "support_tickets_CS_batch1.parquet",
    "support_tickets_CS_batch2.parquet",
    "support_tickets_CS_batch3.parquet",
    "EOL_synthetic_270.parquet",
    "FILESERVICE_synthetic_269_reviewed.parquet",
    "O365_synthetic_270.parquet",
    "support_tickets_Software_batch_full.parquet",
    "support_tickets_SupportGeneral_batch_full_reviewed.parquet",
]

frames = [pd.read_parquet(folder / name) for name in files]
df = pd.concat(frames, ignore_index=True)

# Standardize source metadata.
df["source_type"] = "AI"

# Keep only the required dataset columns.
columns = [
    "text", "label", "category",
    "source_type", "language", "scenario_id"
]
df = df[columns]

# Validate before saving.
assert len(df) == 1949, f"Expected 1949 records, got {len(df)}"
assert df["text"].is_unique, "Duplicate ticket text found"
assert df["scenario_id"].is_unique, "Duplicate scenario IDs found"
assert df.isna().sum().sum() == 0, "Missing values found"
assert set(df["source_type"]) == {"AI"}
assert set(df["language"]) == {"en"}

output = output_dir / "synthetic_tickets_final.parquet"
df.to_parquet(output, index=False)

print("SYNTHETIC DATASET CREATED")
print("Records:", len(df))
print("Columns:", list(df.columns))
print("\nCategory counts:")
print(df["category"].value_counts().sort_index())
print("\nSource types:")
print(df["source_type"].value_counts())
print("\nLanguages:")
print(df["language"].value_counts())
print("\nSaved to:", output)
