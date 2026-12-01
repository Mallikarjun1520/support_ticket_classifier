
import pandas as pd

train = pd.read_parquet(
    "data/raw/train-00000-of-00001.parquet"
)

test = pd.read_parquet(
    "data/raw/test-00000-of-00001.parquet"
)

label_names = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}

# Find training texts assigned multiple labels
print("\n========== TRAINING LABEL CONFLICTS ==========")

train_conflicts = (
    train.groupby("text")
    .agg(
        labels=("label", lambda x: sorted(set(x))),
        occurrences=("label", "size")
    )
    .reset_index()
)

train_conflicts = train_conflicts[
    train_conflicts["labels"].apply(len) > 1
]

for _, row in train_conflicts.iterrows():
    print("\nText:", row["text"])
    print("Labels:", [
        label_names[x] for x in row["labels"]
    ])
    print("Occurrences:", row["occurrences"])


# Group both datasets by exact ticket text
train_groups = train.groupby("text")["label"].agg(
    lambda x: set(x)
)

test_groups = test.groupby("text")["label"].agg(
    lambda x: set(x)
)

overlap = set(train_groups.index) & set(test_groups.index)

print("\n========== CROSS-SPLIT CONFLICTS ==========")

conflict_count = 0

for text in sorted(overlap):

    train_labels = train_groups[text]
    test_labels = test_groups[text]

    if train_labels != test_labels:
        conflict_count += 1

        print("\nText:", text)

        print("Training labels:", [
            label_names[x] for x in sorted(train_labels)
        ])

        print("Testing labels:", [
            label_names[x] for x in sorted(test_labels)
        ])

        print("Training occurrences:",
              (train["text"] == text).sum())

        print("Testing occurrences:",
              (test["text"] == text).sum())

print("\nTotal cross-split conflicting texts:",
      conflict_count)

print("\nInvestigation completed.")
