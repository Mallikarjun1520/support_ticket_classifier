import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

processed = Path("data/processed")

real = pd.read_parquet(processed / "real_train_option_a.parquet")
synthetic = pd.read_parquet(processed / "synthetic_tickets_final.parquet")
test = pd.read_parquet(processed / "real_test_option_a.parquet")

def normalize(series):
    return (
        series.astype(str)
        .str.casefold()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

# Create normalized comparison keys.
real = real.copy()
synthetic = synthetic.copy()
test = test.copy()

real["_key"] = normalize(real["text"])
synthetic["_key"] = normalize(synthetic["text"])
test["_key"] = normalize(test["text"])

# Remove duplicate real training tickets under normalization.
real = real.drop_duplicates("_key", keep="first").copy()

# Preserve test data and remove any matching training tickets.
test_keys = set(test["_key"])
before = len(real)
real = real[~real["_key"].isin(test_keys)].copy()
removed = before - len(real)

# Confirm synthetic data does not overlap with test.
synthetic_test_overlap = set(synthetic["_key"]) & test_keys
assert len(synthetic_test_overlap) == 0

# Stratified real-only validation split.
real_train, validation = train_test_split(
    real,
    test_size=0.20,
    random_state=42,
    stratify=real["label"]
)

columns = ["text", "label", "category", "source_type"]

real_train = real_train[columns].copy()
validation = validation[columns].copy()
synthetic = synthetic[columns].copy()

# Synthetic data joins training only.
final_train = pd.concat(
    [real_train, synthetic],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

# Final normalized leakage checks.
train_keys = set(normalize(final_train["text"]))
validation_keys = set(normalize(validation["text"]))
test_keys = set(normalize(test["text"]))

assert train_keys.isdisjoint(validation_keys)
assert train_keys.isdisjoint(test_keys)
assert validation_keys.isdisjoint(test_keys)

assert len(test) == 554
assert len(real_train) + len(validation) == len(real)
assert len(synthetic) == 1949
assert final_train["label"].between(0, 6).all()

# Save final training and validation artifacts.
final_train.to_parquet(
    processed / "train_final.parquet", index=False
)
validation.to_parquet(
    processed / "validation_real.parquet", index=False
)

print("=" * 55)
print("FINAL DATASET PIPELINE")
print("=" * 55)

print("Overlapping real training tickets removed:", removed)
print("Remaining real training candidates:", len(real))
print("Real training after split:", len(real_train))
print("Real validation:", len(validation))
print("Synthetic training:", len(synthetic))
print("Final training total:", len(final_train))
print("Real test:", len(test))

print("\nTraining category distribution:")
print(final_train["category"].value_counts().sort_index())

print("\nValidation category distribution:")
print(validation["category"].value_counts().sort_index())

print("\nLeakage checks:")
print("Train-validation:", len(train_keys & validation_keys))
print("Train-test:", len(train_keys & test_keys))
print("Validation-test:", len(validation_keys & test_keys))

print("\nSaved:")
print(processed / "train_final.parquet")
print(processed / "validation_real.parquet")

print("\nALL ASSERTIONS PASSED")
