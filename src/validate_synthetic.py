
import pandas as pd

path = "data\synthetic\support_tickets_AD_batch1.parquet"

df = pd.read_parquet(path)

print("========== BASIC INFORMATION ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 10 records:")
print(df.head(10).to_string(index=False))

print("\n========== DATA QUALITY ==========")
print("Missing values:\n", df.isnull().sum())
print("Exact duplicate texts:", df["text"].duplicated().sum())

print("\n========== LABEL VALIDATION ==========")

expected = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}

print("Label distribution:")
print(df["label"].value_counts())

print("\nIncorrect category mappings:")
for _, row in df.iterrows():
    if expected.get(row["label"]) != row["category"]:
        print(row["text"], row["label"], row["category"])

print("\nSource distribution:")
print(df["source_type"].value_counts())

print("\nLanguage distribution:")
print(df["language"].value_counts())

print("\nUnique scenario IDs:", df["scenario_id"].nunique())

print("\n========== TICKET LENGTH ==========")
print(df["text"].str.len().describe())

print("\n========== FULL BATCH ==========")
for i, row in df.iterrows():
    print(f"\n{i+1}. {row['text']}")
    print("Label:", row["label"], "-", row["category"])

print("\nValidation inspection completed.")
