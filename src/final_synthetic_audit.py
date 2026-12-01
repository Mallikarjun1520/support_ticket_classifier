import pandas as pd
from pathlib import Path

folder = Path("data/synthetic")

files = {
    "Active Directory": [
        "support_tickets_AD_batch1.parquet",
        "support_tickets_AD_batch2.parquet",
        "support_tickets_AD_batch3.parquet",
        "support_tickets_AD_batch4.parquet",
    ],
    "Computer-Services": [
        "support_tickets_CS_batch1.parquet",
        "support_tickets_CS_batch2.parquet",
        "support_tickets_CS_batch3.parquet",
    ],
    "EOL": ["EOL_synthetic_270.parquet"],
    "Fileservice": ["FILESERVICE_synthetic_269_reviewed.parquet"],
    "O365": ["O365_synthetic_270.parquet"],
    "Software": ["support_tickets_Software_batch_full.parquet"],
    "Support general": [
        "support_tickets_SupportGeneral_batch_full_reviewed.parquet"
    ],
}

label_map = {
    "Active Directory": 0,
    "Computer-Services": 1,
    "EOL": 2,
    "Fileservice": 3,
    "O365": 4,
    "Software": 5,
    "Support general": 6,
}

frames = []

for expected_category, filenames in files.items():
    for filename in filenames:
        path = folder / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        df = pd.read_parquet(path)
        df["audit_file"] = filename
        frames.append(df)

data = pd.concat(frames, ignore_index=True)

# The reviewed Support general file contains two tickets
# now classified as Computer-Services.
data = data.copy()

print("=" * 60)
print("SYNTHETIC DATASET FINAL AUDIT")
print("=" * 60)

# Remove the two transferred tickets from Support general
# and include them in Computer-Services.
data.loc[data["category"] == "Computer-Services", "label"] = 1
data.loc[data["category"] == "Support general", "label"] = 6

print("\n1. CATEGORY COUNTS")
print("-" * 40)
print(data["category"].value_counts().sort_index())

print("\n2. LABEL-CATEGORY CONSISTENCY")
print("-" * 40)
data["expected_label"] = data["category"].map(label_map)
mismatch = data[data["label"] != data["expected_label"]]

print("Mismatches:", len(mismatch))
if len(mismatch):
    print(mismatch[["text", "category", "label"]].to_string(index=False))

print("\n3. MISSING VALUES")
print("-" * 40)
print(data[["text", "label", "category", "source_type",
            "language", "scenario_id"]].isna().sum())

print("\n4. EMPTY TICKET TEXT")
print("-" * 40)
print("Empty texts:", data["text"].astype(str).str.strip().eq("").sum())

print("\n5. EXACT DUPLICATE TEXT")
print("-" * 40)
duplicates = data[data.duplicated("text", keep=False)]
print("Duplicate rows:", len(duplicates))
if len(duplicates):
    print(duplicates[["text", "category", "scenario_id"]].to_string(index=False))

print("\n6. DUPLICATE SCENARIO IDs")
print("-" * 40)
duplicate_ids = data[data.duplicated("scenario_id", keep=False)]
print("Duplicate ID rows:", len(duplicate_ids))
if len(duplicate_ids):
    print(duplicate_ids[["scenario_id", "category"]].to_string(index=False))

print("\n7. TOTALS")
print("-" * 40)
print("Total records:", len(data))
print("Unique categories:", data["category"].nunique())
print("Unique ticket texts:", data["text"].nunique())
print("Unique scenario IDs:", data["scenario_id"].nunique())

print("\nAUDIT COMPLETE")
