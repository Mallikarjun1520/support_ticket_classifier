
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "tickets_split.csv"
MODEL_DIR = ROOT / "models" / "baseline_47k"
RESULT_DIR = ROOT / "results" / "baseline_47k"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

train = df[df["split"] == "train"]
val = df[df["split"] == "validation"]

X_train = train["Document"].astype(str)
y_train = train["Topic_group"]

X_val = val["Document"].astype(str)
y_val = val["Topic_group"]

# Build model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# Train
print("Training TF-IDF + Logistic Regression...")
model.fit(X_train, y_train)

# Validation predictions
predictions = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("Accuracy:", accuracy_score(y_val, predictions))
print("Macro F1:", f1_score(y_val, predictions, average="macro"))
print("Weighted F1:", f1_score(y_val, predictions, average="weighted"))

print("\nClassification Report:")
print(classification_report(y_val, predictions, zero_division=0))

# Save model
joblib.dump(model, MODEL_DIR / "tfidf_logistic_regression.joblib")

# Save validation predictions
pd.DataFrame({
    "text": X_val,
    "actual": y_val,
    "predicted": predictions
}).to_csv(RESULT_DIR / "validation_predictions.csv", index=False)

# Save confusion matrix
labels = sorted(df["Topic_group"].unique())
cm = confusion_matrix(y_val, predictions, labels=labels)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv(RESULT_DIR / "confusion_matrix.csv")

print("\nModel and evaluation files saved successfully!")
