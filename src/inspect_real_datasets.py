import pandas as pd
from pathlib import Path

files = {
    "Original Train": "data/raw/train-00000-of-00001.parquet",
    "Original Test": "data/raw/test-00000-of-00001.parquet",
    "Clean Train": "data/processed/train_clean.parquet",
    "Clean Test": "data/processed/test_clean.parquet",
}

for name, filepath in files.items():
    df = pd.read_parquet(filepath)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

    if "label" in df.columns:
        print("\nLabel distribution:")
        print(df["label"].value_counts().sort_index())

    if "text" in df.columns:
        print("\nMissing text:", df["text"].isna().sum())
        print("Duplicate texts:", df["text"].duplicated().sum())
        print("Unique texts:", df["text"].nunique())

        print("\nSample tickets:")
        for ticket in df["text"].dropna().head(2):
            print("-", str(ticket)[:250])

