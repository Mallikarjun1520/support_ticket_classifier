
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "results/baseline_47k/validation_predictions.csv"
OUTPUT = ROOT / "results/baseline_47k/misclassified_tickets.csv"

df = pd.read_csv(INPUT)

errors = df[df["actual"] != df["predicted"]].copy()

print("Total validation tickets:", len(df))
print("Incorrect predictions:", len(errors))
print("Error rate:", round(len(errors) / len(df) * 100, 2), "%")

print("\nTOP CONFUSION PAIRS:")
pairs = (
    errors.groupby(["actual", "predicted"])
    .size()
    .sort_values(ascending=False)
    .head(15)
)

print(pairs.to_string())

print("\nERRORS BY ACTUAL CATEGORY:")
print(errors["actual"].value_counts().to_string())

# Save all mistakes for manual inspection
errors.to_csv(OUTPUT, index=False)

print("\nSaved misclassified tickets to:", OUTPUT)

print("\nSAMPLE MISTAKES:")
for _, row in errors.head(10).iterrows():
    print("\nActual:", row["actual"])
    print("Predicted:", row["predicted"])
    print("Ticket:", str(row["text"])[:500])
