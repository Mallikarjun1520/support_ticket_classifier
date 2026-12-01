
import pandas as pd

train_path = "data/raw/train-00000-of-00001.parquet"
test_path = "data/raw/test-00000-of-00001.parquet"

# Load both datasets
train_df = pd.read_parquet(train_path)
test_df = pd.read_parquet(test_path)

datasets = {
    "TRAINING": train_df,
    "TESTING": test_df
}

for name, df in datasets.items():

    print(f"\n{'='*50}")
    print(f"{name} DATASET")
    print("="*50)

    print("Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nClass distribution:")
    if "label" in df.columns:
        print(df["label"].value_counts(dropna=False))
    else:
        print("No 'label' column found. Check the target column.")

    if "text" in df.columns:
        print("\nText length statistics:")
        print(df["text"].astype(str).str.len().describe())

        print("\nEmpty text records:")
        print((df["text"].fillna("").str.strip() == "").sum())

# Check exact text overlap between splits
if "text" in train_df.columns and "text" in test_df.columns:
    train_texts = set(train_df["text"].dropna())
    test_texts = set(test_df["text"].dropna())

    print("\n========== CROSS-SPLIT CHECK ==========")
    print("Exact overlapping tickets:", len(train_texts & test_texts))
