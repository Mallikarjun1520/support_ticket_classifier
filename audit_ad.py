
import pandas as pd

df = pd.read_parquet("data/processed/train_final.parquet")

labels = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}

df["category_name"] = df["label"].map(labels)

# Source distribution by category
counts = pd.crosstab(
    df["category_name"],
    df["source_type"]
)

percentages = pd.crosstab(
    df["category_name"],
    df["source_type"],
    normalize="index"
) * 100

print("\n========== SOURCE COUNTS ==========")
print(counts)

print("\n========== SOURCE PERCENTAGES ==========")
print(percentages.round(2))

print("\n========== TOTAL TRAINING DISTRIBUTION ==========")
print(df["category_name"].value_counts())

# Save results
counts.to_csv("results/all_class_source_counts.csv")
percentages.to_csv("results/all_class_source_percentages.csv")

print("\nSaved source distribution reports.")
