
from pathlib import Path
import pandas as pd

ROOT = Path("data/synthetic")

EXPECTED_COLUMNS = {
    "text", "label", "category",
    "source_type", "language", "scenario_id"
}

EXPECTED_LABELS = {
    "Active Directory": 0,
    "Computer-Services": 1,
    "EOL": 2,
    "Fileservice": 3,
    "O365": 4,
    "Software": 5,
    "Support general": 6,
}

files = sorted(ROOT.rglob("*.parquet"))

if not files:
    print("No Parquet files found!")
    raise SystemExit

print(f"Found {len(files)} Parquet files\n")
print("=" * 75)

for path in files:
    print(f"\nFILE: {path.name}")

    try:
        df = pd.read_parquet(path)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        missing_columns = EXPECTED_COLUMNS - set(df.columns)
        if missing_columns:
            print("MISSING COLUMNS:", missing_columns)
            continue

        print("Missing values:")
        print(df[list(EXPECTED_COLUMNS)].isna().sum().to_dict())

        print("Label distribution:")
        print(df["label"].value_counts().sort_index().to_dict())

        print("Category distribution:")
        print(df["category"].value_counts().to_dict())

        print("Source distribution:")
        print(df["source_type"].value_counts().to_dict())

        print("Language distribution:")
        print(df["language"].value_counts().to_dict())

        print("Duplicate ticket texts:",
              df["text"].duplicated().sum())

        print("Duplicate scenario IDs:",
              df["scenario_id"].duplicated().sum())

        print("Unique scenario IDs:",
              df["scenario_id"].nunique())

        print("Empty ticket texts:",
              (df["text"].astype(str).str.strip() == "").sum())

        print("Unique labels:", sorted(df["label"].dropna().unique()))
        print("Unique categories:",
              sorted(df["category"].dropna().unique()))

    except Exception as e:
        print("ERROR:", str(e))

    print("-" * 75)

print("\nAUDIT SCAN COMPLETED")
