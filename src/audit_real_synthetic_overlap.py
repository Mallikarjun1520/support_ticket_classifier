import pandas as pd

real_train = pd.read_parquet(
    "data/processed/real_train_option_a.parquet"
)
real_test = pd.read_parquet(
    "data/processed/real_test_option_a.parquet"
)
synthetic = pd.read_parquet(
    "data/processed/synthetic_tickets_final.parquet"
)

def normalize(series):
    return (
        series.astype(str)
        .str.casefold()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

real_train["normalized"] = normalize(real_train["text"])
real_test["normalized"] = normalize(real_test["text"])
synthetic["normalized"] = normalize(synthetic["text"])

train_texts = set(real_train["normalized"])
test_texts = set(real_test["normalized"])
synthetic_texts = set(synthetic["normalized"])

train_overlap = train_texts & synthetic_texts
test_overlap = test_texts & synthetic_texts

print("=" * 60)
print("REAL-SYNTHETIC OVERLAP AUDIT")
print("=" * 60)

print("\nReal training tickets:", len(real_train))
print("Real test tickets:", len(real_test))
print("Synthetic tickets:", len(synthetic))

print("\n1. REAL TRAIN vs SYNTHETIC")
print("Exact overlaps:", len(train_overlap))

print("\n2. REAL TEST vs SYNTHETIC")
print("Exact overlaps:", len(test_overlap))

if test_overlap:
    print("\nWARNING: Synthetic tickets matching held-out test:")
    matches = synthetic[
        synthetic["normalized"].isin(test_overlap)
    ]
    print(matches[["text", "category", "scenario_id"]].to_string(index=False))

if train_overlap:
    print("\nSynthetic tickets matching real training:")
    matches = synthetic[
        synthetic["normalized"].isin(train_overlap)
    ]
    print(matches[["text", "category", "scenario_id"]].to_string(index=False))

print("\n3. CATEGORY LABEL CHECK FOR OVERLAPS")
for text in sorted(train_overlap | test_overlap):
    real_rows = pd.concat([real_train, real_test])
    real_rows = real_rows[real_rows["normalized"] == text]
    synthetic_rows = synthetic[synthetic["normalized"] == text]

    print("\nReal labels:", real_rows["label"].unique().tolist())
    print("Synthetic labels:", synthetic_rows["label"].unique().tolist())

print("\nAUDIT COMPLETE - NO FILES MODIFIED")
