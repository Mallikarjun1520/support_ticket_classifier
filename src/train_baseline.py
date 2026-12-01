import pandas as pd
import joblib
import json

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

train_path = ROOT / "data/processed/train_final.parquet"
val_path = ROOT / "data/processed/validation_real.parquet"

model_dir = ROOT / "models"
results_dir = ROOT / "results"

model_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

print("Loading datasets...")

train = pd.read_parquet(train_path)
val = pd.read_parquet(val_path)

X_train = train["text"]
y_train = train["label"]

X_val = val["text"]
y_val = val["label"]

print("Training records:", len(train))
print("Validation records:", len(val))

print("\nBuilding TF-IDF + Logistic Regression pipeline...")

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            max_features=100000
        )
    ),
    (
        "classifier",
        LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])

print("\nTraining baseline model...")
pipeline.fit(X_train, y_train)

print("\nEvaluating on real validation data...")

predictions = pipeline.predict(X_val)

accuracy = accuracy_score(y_val, predictions)
macro_f1 = f1_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_val,
    predictions,
    average="weighted",
    zero_division=0
)

labels = list(range(7))

report = classification_report(
    y_val,
    predictions,
    labels=labels,
    target_names=[
        "Active Directory",
        "Computer-Services",
        "EOL",
        "Fileservice",
        "O365",
        "Software",
        "Support general"
    ],
    zero_division=0
)

print("\n" + "=" * 55)
print("BASELINE VALIDATION RESULTS")
print("=" * 55)

print(f"Accuracy:    {accuracy:.4f}")
print(f"Macro F1:    {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions, labels=labels))

# Save trained pipeline.
model_path = model_dir / "tfidf_logistic_regression.joblib"
joblib.dump(pipeline, model_path)

# Save validation metrics.
metrics = {
    "model": "TF-IDF + Logistic Regression",
    "training_records": len(train),
    "validation_records": len(val),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1
}

with open(results_dir / "baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nModel saved:", model_path)
print("Metrics saved:", results_dir / "baseline_metrics.json")
print("\nBASELINE TRAINING COMPLETE")
