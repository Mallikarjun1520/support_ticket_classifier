import pandas as pd
from pathlib import Path

raw = Path("data/raw")
out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)

train = pd.read_parquet(
    raw / "train-00000-of-00001.parquet"
).copy()

test = pd.read_parquet(
    raw / "test-00000-of-00001.parquet"
).copy()

def normalize(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

train["normalized_text"] = normalize(train["text"])
test["normalized_text"] = normalize(test["text"])

# Identify conflicting tickets across both original splits.
combined = pd.concat([train, test], ignore_index=True)
label_counts = combined.groupby("normalized_text")["label"].nunique()
conflicts = set(label_counts[label_counts > 1].index)

# Exclude ambiguous tickets.
train = train[~train["normalized_text"].isin(conflicts)].copy()
test = test[~test["normalized_text"].isin(conflicts)].copy()

# Remove duplicates within each split.
train = train.drop_duplicates("normalized_text", keep="first")
test = test.drop_duplicates("normalized_text", keep="first")

# Preserve test copies and remove them from training.
test_texts = set(test["normalized_text"])
train = train[~train["normalized_text"].isin(test_texts)].copy()

# Add traceability metadata.
category_map = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general",
}

def prepare(df, split):
    result = df[["text", "label"]].copy()
    result["category"] = result["label"].map(category_map)
    result["source_type"] = "real"
    result["original_split"] = split
    return result.reset_index(drop=True)

real_train = prepare(train, "train")
real_test = prepare(test, "test")

# Final safety checks.
assert len(real_train) == 922, len(real_train)
assert len(real_test) == 554, len(real_test)
assert set(real_train["text"]).isdisjoint(set(real_test["text"]))
assert real_train["category"].notna().all()
assert real_test["category"].notna().all()

train_path = out / "real_train_option_a.parquet"
test_path = out / "real_test_option_a.parquet"

real_train.to_parquet(train_path, index=False)
real_test.to_parquet(test_path, index=False)

print("=" * 55)
print("REPAIRED REAL DATASETS SAVED")
print("=" * 55)

print("\nReal training:", len(real_train))
print("Real test:", len(real_test))

print("\nTraining category distribution:")
print(real_train["category"].value_counts().sort_index())

print("\nTest category distribution:")
print(real_test["category"].value_counts().sort_index())

print("\nEOL training:", (real_train["label"] == 2).sum())
print("EOL test:", (real_test["label"] == 2).sum())

print("\nTrain-test overlap:", len(
    set(real_train["text"]) & set(real_test["text"])
))

print("\nSaved files:")
print(train_path)
print(test_path)

print("\nOriginal raw files were not modified.")
