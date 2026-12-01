import pandas as pd

real = pd.read_parquet("data/processed/real_train_option_a.parquet")
synthetic = pd.read_parquet("data/processed/synthetic_tickets_final.parquet")
test = pd.read_parquet("data/processed/real_test_option_a.parquet")

def normalize(series):
    return (
        series.astype(str)
        .str.casefold()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

real["normalized"] = normalize(real["text"])
synthetic["normalized"] = normalize(synthetic["text"])
test["normalized"] = normalize(test["text"])

real_overlap = set(real["normalized"]) & set(test["normalized"])
synthetic_overlap = set(synthetic["normalized"]) & set(test["normalized"])

print("REAL TRAIN vs TEST:", len(real_overlap))
print("SYNTHETIC vs TEST:", len(synthetic_overlap))

if real_overlap:
    print("\nREAL TRAIN TICKETS THAT OVERLAP TEST:")
    print(
        real[real["normalized"].isin(real_overlap)]
        [["text", "label", "category"]]
        .to_string(index=False)
    )

if synthetic_overlap:
    print("\nSYNTHETIC TICKETS THAT OVERLAP TEST:")
    print(
        synthetic[synthetic["normalized"].isin(synthetic_overlap)]
        [["text", "label", "category", "scenario_id"]]
        .to_string(index=False)
    )

print("\nNo files modified.")
