
import pandas as pd
from pathlib import Path

# Load original files
train = pd.read_parquet(
    "data/raw/train-00000-of-00001.parquet"
)

test = pd.read_parquet(
    "data/raw/test-00000-of-00001.parquet"
)

original_train_count = len(train)
original_test_count = len(test)

# Category mapping
label_names = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}

# 1. Find texts with conflicting labels across either split
combined = pd.concat(
    [train, test],
    ignore_index=True
)

label_counts = combined.groupby("text")["label"].nunique()

conflicting_texts = set(
    label_counts[label_counts > 1].index
)

print("Conflicting texts found:", len(conflicting_texts))

# 2. Remove conflicting texts from both splits
train = train[~train["text"].isin(conflicting_texts)].copy()
test = test[~test["text"].isin(conflicting_texts)].copy()

# 3. Remove exact duplicate texts from training
train_before = len(train)
train = train.drop_duplicates(
    subset="text",
    keep="first"
).reset_index(drop=True)

train_duplicates_removed = train_before - len(train)

# 4. Remove train-test overlap from testing
train_texts = set(train["text"])

test_before_overlap = len(test)

test = test[~test["text"].isin(train_texts)].copy()

overlap_removed = test_before_overlap - len(test)

# 5. Deduplicate remaining testing records
test_before_dedup = len(test)

test = test.drop_duplicates(
    subset="text",
    keep="first"
).reset_index(drop=True)

test_duplicates_removed = test_before_dedup - len(test)

# 6. Save cleaned datasets
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

train.to_parquet(
    output_dir / "train_clean.parquet",
    index=False
)

test.to_parquet(
    output_dir / "test_clean.parquet",
    index=False
)

# 7. Generate cleaning report
print("\n========== CLEANING REPORT ==========")

print("Original training records:", original_train_count)
print("Cleaned training records:", len(train))
print("Training duplicates removed:", train_duplicates_removed)

print("\nOriginal testing records:", original_test_count)
print("Cleaned testing records:", len(test))
print("Testing duplicates removed:", test_duplicates_removed)
print("Train-test overlap records removed:", overlap_removed)

print("\n========== CLEANED CLASS DISTRIBUTION ==========")

for name, df in [("TRAIN", train), ("TEST", test)]:
    print(f"\n{name}")

    counts = df["label"].value_counts().sort_index()

    for label, count in counts.items():
        print(f"{label_names[label]}: {count}")

# 8. Final verification
remaining_overlap = (
    set(train["text"]) & set(test["text"])
)

print("\n========== FINAL VALIDATION ==========")
print("Training duplicate texts:", train["text"].duplicated().sum())
print("Testing duplicate texts:", test["text"].duplicated().sum())
print("Remaining train-test overlap:", len(remaining_overlap))
print("Missing training values:", train.isnull().sum().sum())
print("Missing testing values:", test.isnull().sum().sum())

print("\nCleaned datasets saved successfully!")
