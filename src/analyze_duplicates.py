
import pandas as pd
from datasets import load_dataset

train = pd.read_parquet(
    "data/raw/train-00000-of-00001.parquet"
)

test = pd.read_parquet(
    "data/raw/test-00000-of-00001.parquet"
)

# 1. Print label mapping from the dataset
dataset = load_dataset("tasksource/it-support-tickets")
label_names = dataset["train"].features["label"].names

print("\n========== LABEL MAPPING ==========")

for i, name in enumerate(label_names):
    print(i, ":", name)

# 2. Investigate duplicate text within training
print("\n========== TRAINING DUPLICATES ==========")

train_duplicates = train[
    train.duplicated(subset="text", keep=False)
].sort_values("text")

print("Rows involved in duplicate text groups:",
      len(train_duplicates))

print("Unique duplicated texts:",
      train_duplicates["text"].nunique())

print("\nRepeated text examples:")
print(train_duplicates[["text", "label"]].head(10).to_string(index=False))

# 3. Check whether identical text has different labels
train_label_counts = (
    train.groupby("text")["label"].nunique()
)

train_conflicts = train_label_counts[
    train_label_counts > 1
]

print("\nTraining texts with conflicting labels:",
      len(train_conflicts))

# 4. Investigate duplicates within testing
print("\n========== TESTING DUPLICATES ==========")

test_duplicates = test[
    test.duplicated(subset="text", keep=False)
]

print("Rows involved in duplicate text groups:",
      len(test_duplicates))

print("Unique duplicated texts:",
      test_duplicates["text"].nunique())

test_label_counts = test.groupby("text")["label"].nunique()

test_conflicts = test_label_counts[test_label_counts > 1]

print("Testing texts with conflicting labels:",
      len(test_conflicts))

# 5. Cross-split overlap investigation
print("\n========== CROSS-SPLIT OVERLAP ==========")

train_unique = set(train["text"])
test_unique = set(test["text"])

overlap = train_unique.intersection(test_unique)

print("Unique overlapping texts:", len(overlap))

train_overlap = train[train["text"].isin(overlap)]
test_overlap = test[test["text"].isin(overlap)]

overlap_details = train_overlap.merge(
    test_overlap,
    on="text",
    suffixes=("_train", "_test")
)

print("Overlapping record pairs:", len(overlap_details))

print("\nSame-label pairs:",
      (overlap_details["label_train"] ==
       overlap_details["label_test"]).sum())

print("\nDifferent-label pairs:",
      (overlap_details["label_train"] !=
       overlap_details["label_test"]).sum())

print("\nSample overlapping tickets:")
print(overlap_details[
    ["text", "label_train", "label_test"]
].head(10).to_string(index=False))

print("\nDuplicate investigation completed.")
