import pandas as pd
from pathlib import Path

train = pd.read_parquet("data/raw/train-00000-of-00001.parquet").copy()
test = pd.read_parquet("data/raw/test-00000-of-00001.parquet").copy()

def normalize(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

# Normalize each split independently.
train["normalized_text"] = normalize(train["text"])
test["normalized_text"] = normalize(test["text"])

train["original_split"] = "train"
test["original_split"] = "test"

data = pd.concat([train, test], ignore_index=True)

print("=" * 65)
print("CORRECTED REAL DATA AUDIT")
print("=" * 65)

print("Original rows:", len(data))
print("Unique normalized tickets:", data["normalized_text"].nunique())

# Unique ticket counts by label.
print("\n1. UNIQUE TICKETS PER LABEL")
print(
    data.groupby("label")["normalized_text"]
    .nunique()
    .sort_index()
)

# Find tickets assigned multiple labels.
label_counts = data.groupby("normalized_text")["label"].nunique()
conflict_texts = label_counts[label_counts > 1].index

print("\n2. CONFLICTING LABELS")
print("Conflicting ticket texts:", len(conflict_texts))

for text in conflict_texts:
    group = data[data["normalized_text"] == text]
    print("\nTicket:", text[:300])
    print(group[["label", "original_split"]].to_string(index=False))

# Train-test overlap.
train_texts = set(train["normalized_text"])
test_texts = set(test["normalized_text"])
overlap = train_texts.intersection(test_texts)

print("\n3. TRAIN-TEST OVERLAP")
print("Unique overlapping tickets:", len(overlap))

overlap_data = data[data["normalized_text"].isin(overlap)]

same_label = 0
conflicting_label = 0

for text in overlap:
    labels = overlap_data.loc[
        overlap_data["normalized_text"] == text, "label"
    ].unique()

    if len(labels) == 1:
        same_label += 1
    else:
        conflicting_label += 1

print("Same-label overlaps:", same_label)
print("Conflicting-label overlaps:", conflicting_label)

# Duplicate rows within each original split.
print("\n4. DUPLICATES WITHIN EACH SPLIT")
print("Train duplicate rows:", train["normalized_text"].duplicated().sum())
print("Test duplicate rows:", test["normalized_text"].duplicated().sum())

# Unique tickets with label conflicts separated from unambiguous tickets.
print("\n5. UNIQUE TICKET STATUS")
print("Total unique texts:", len(label_counts))
print("Unambiguous texts:", int((label_counts == 1).sum()))
print("Conflicting texts:", int((label_counts > 1).sum()))

print("\nAUDIT COMPLETE - NO FILES MODIFIED")
