import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[1]

model = joblib.load(
    ROOT / "models/tfidf_logistic_regression.joblib"
)

val = pd.read_parquet(
    ROOT / "data/processed/validation_real.parquet"
)

X = val["text"]
y_true = val["label"]

predictions = model.predict(X)
probabilities = model.predict_proba(X)

class_names = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}

results = val[["text", "label", "category"]].copy()

results["predicted_label"] = predictions
results["predicted_category"] = results[
    "predicted_label"
].map(class_names)

results["confidence"] = probabilities.max(axis=1)

# Difference between highest and second-highest probabilities.
sorted_probs = pd.DataFrame(
    probabilities
).apply(
    lambda row: row.sort_values(ascending=False).values,
    axis=1
)

results["confidence_margin"] = [
    values[0] - values[1] for values in sorted_probs
]

results["correct"] = (
    results["label"] == results["predicted_label"]
)

results["actual_category"] = results["label"].map(class_names)

errors = results[~results["correct"]].copy()

output_dir = ROOT / "results"
output_dir.mkdir(exist_ok=True)

results.to_parquet(
    output_dir / "baseline_validation_predictions.parquet",
    index=False
)

errors.to_parquet(
    output_dir / "baseline_misclassified_tickets.parquet",
    index=False
)

print("=" * 60)
print("BASELINE ERROR ANALYSIS")
print("=" * 60)

print("\nCorrect predictions:", results["correct"].sum())
print("Incorrect predictions:", len(errors))

print("\nMISCLASSIFICATIONS BY ACTUAL CATEGORY")

if len(errors):
    print(errors.groupby("actual_category").size().sort_values(
        ascending=False
    ))

print("\nMOST COMMON CONFUSIONS")

if len(errors):
    print(
        errors.groupby(
            ["actual_category", "predicted_category"]
        ).size().sort_values(ascending=False).head(15)
    )

print("\nLOW-CONFIDENCE PREDICTIONS")

print(
    results.sort_values("confidence").head(10)[
        ["text", "actual_category", "predicted_category",
         "confidence", "correct"]
    ].to_string(index=False)
)

print("\nSAVED:")
print("results/baseline_validation_predictions.parquet")
print("results/baseline_misclassified_tickets.parquet")

print("\nERROR ANALYSIS COMPLETE")
