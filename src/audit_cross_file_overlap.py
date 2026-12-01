
from pathlib import Path
from itertools import combinations
import pandas as pd

ROOT = Path("data/synthetic")
files = sorted(ROOT.glob("*.parquet"))

data = {}

for path in files:
    df = pd.read_parquet(path)
    data[path.name] = df

print("\n========== CROSS-FILE OVERLAP AUDIT ==========\n")

for (name_a, df_a), (name_b, df_b) in combinations(data.items(), 2):
    text_overlap = len(
        set(df_a["text"].astype(str)) &
        set(df_b["text"].astype(str))
    )

    id_overlap = len(
        set(df_a["scenario_id"].astype(str)) &
        set(df_b["scenario_id"].astype(str))
    )

    if text_overlap or id_overlap:
        print(f"{name_a} <-> {name_b}")
        print("  Matching ticket texts:", text_overlap)
        print("  Matching scenario IDs:", id_overlap)
        print()

print("\n========== CATEGORY SUMMARY ==========\n")

for category, label in {
    "Active Directory": 0,
    "Computer-Services": 1,
    "EOL": 2,
    "Fileservice": 3,
    "O365": 4,
    "Software": 5,
    "Support general": 6,
}.items():

    category_frames = [
        df for df in data.values()
        if (df["label"] == label).all()
    ]

    if not category_frames:
        continue

    combined = pd.concat(category_frames, ignore_index=True)

    print(category)
    print("  Rows across files:", len(combined))
    print("  Unique ticket texts:", combined["text"].nunique())
    print("  Unique scenario IDs:", combined["scenario_id"].nunique())
    print("  Source types:", combined["source_type"].value_counts().to_dict())
    print()

print("CROSS-FILE AUDIT COMPLETED")
