import pandas as pd

train = pd.read_parquet("data/raw/train-00000-of-00001.parquet").copy()
test = pd.read_parquet("data/raw/test-00000-of-00001.parquet").copy()

def normalize(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

train["normalized_text"] = normalize(train["text"])
test["normalized_text"] = normalize(test["text"])

# Identify ambiguous tickets across both splits.
combined = pd.concat([train, test], ignore_index=True)
label_counts = combined.groupby("normalized_text")["label"].nunique()
conflicts = set(label_counts[label_counts > 1].index)

# Remove ambiguous ticket(s) from both splits.
train = train[~train["normalized_text"].isin(conflicts)].copy()
test = test[~test["normalized_text"].isin(conflicts)].copy()

# Deduplicate within each split.
train = train.drop_duplicates("normalized_text", keep="first")
test = test.drop_duplicates("normalized_text", keep="first")

# Keep test copies; remove matching tickets from training.
test_texts = set(test["normalized_text"])
train = train[~train["normalized_text"].isin(test_texts)].copy()

print("=" * 60)
print("OPTION A - PROPOSED REAL DATA SPLIT")
print("=" * 60)

print("\nOriginal train rows:", 1572)
print("Original test rows:", 657)

print("\nFinal real training candidates:", len(train))
print("Final real test candidates:", len(test))

print("\nTRAIN CATEGORY DISTRIBUTION")
print(train["label"].value_counts().sort_index())

print("\nTEST CATEGORY DISTRIBUTION")
print(test["label"].value_counts().sort_index())

print("\nEOL CHECK (Label 2)")
print("Training EOL:", (train["label"] == 2).sum())
print("Test EOL:", (test["label"] == 2).sum())

print("\nLEAKAGE CHECK")
print(
    "Train-test overlap:",
    len(set(train["normalized_text"]) & set(test["normalized_text"]))
)

print("\nCONFLICTING LABELS REMAINING")
check = pd.concat([train, test], ignore_index=True)
print(
    int((check.groupby("normalized_text")["label"].nunique() > 1).sum())
)

print("\nPREVIEW ONLY - NO FILES CREATED OR MODIFIED")
