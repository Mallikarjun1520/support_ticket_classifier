
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "raw" / "tickets_final.csv"
OUTPUT = ROOT / "data" / "processed" / "tickets_split.csv"

df = pd.read_csv(INPUT)

# Give every ordinary ticket its own group.
# Keep tickets from the same template cluster together.
df["group_id"] = [
    f"row_{i}" if cluster == "none" else cluster
    for i, cluster in enumerate(df["template_cluster"])
]

# Seven folds: approximately 71.4% train, 14.3% validation, 14.3% test.
splitter = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

folds = list(
    splitter.split(df, df["Topic_group"], groups=df["group_id"])
)

df["split"] = ""

df.loc[folds[0][1], "split"] = "test"
df.loc[folds[1][1], "split"] = "validation"

train_indices = [
    idx
    for fold_number in range(2, 7)
    for idx in folds[fold_number][1]
]
df.loc[train_indices, "split"] = "train"

# Verify that no template cluster crosses splits.
template_rows = df[df["template_cluster"] != "none"]
cluster_split_counts = (
    template_rows.groupby("template_cluster")["split"].nunique()
)

assert (cluster_split_counts == 1).all()
assert (df["split"] != "").all()

df.drop(columns=["group_id"]).to_csv(OUTPUT, index=False)

print("Split completed!")
print("\nSplit sizes:")
print(df["split"].value_counts())

print("\nClass distribution by split:")
print(pd.crosstab(df["Topic_group"], df["split"]))

print("\nTemplate cluster assignment:")
print(pd.crosstab(df["template_cluster"], df["split"]))

print(f"\nSaved to: {OUTPUT}")
