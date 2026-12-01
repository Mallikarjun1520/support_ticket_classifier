import pandas as pd
from pathlib import Path

source = Path("data/synthetic/support_tickets_SupportGeneral_batch_full.parquet")
output = Path("data/synthetic/support_tickets_SupportGeneral_batch_full_reviewed.parquet")

df = pd.read_parquet(source)

changes = {
    "I've received a laptop that doesn't have the right language keyboard": "Pair 21",
    "My company laptop screen seems dimmer than it should be": "Pair 25",
}

for phrase, pair in changes.items():
    mask = df["text"].str.contains(phrase, case=False, regex=False, na=False)
    count = int(mask.sum())

    if count != 1:
        raise ValueError(f"{pair}: expected exactly 1 matching ticket, found {count}")

    df.loc[mask, "label"] = 1
    df.loc[mask, "category"] = "Computer-Services"
    print(f"{pair}: relabelled successfully")

df.to_parquet(output, index=False)

print("\nOriginal records:", len(pd.read_parquet(source)))
print("Reviewed records:", len(df))
print("Saved:", output)
print("\nUpdated category counts:")
print(df["category"].value_counts())
