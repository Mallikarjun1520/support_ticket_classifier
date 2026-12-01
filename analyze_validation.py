
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)


# -----------------------------------------
# 1. PATHS AND CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "validation_real.parquet"
)

MODEL_PATH = BASE_DIR / "models" / "xlm_roberta"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "validation_predictions.csv"
THRESHOLD_PATH = RESULTS_DIR / "threshold_analysis.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 128
BATCH_SIZE = 16


# -----------------------------------------
# 2. LABEL MAPPING
# -----------------------------------------

LABELS = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}


# -----------------------------------------
# 3. LOAD DATA
# -----------------------------------------

print("\nLoading validation dataset...")

df = pd.read_parquet(DATA_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

required_columns = {"text", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Expected columns {required_columns}, "
        f"but found {df.columns.tolist()}"
    )

if df["text"].isna().any():
    raise ValueError("Validation data contains missing text.")

df["label"] = df["label"].astype(int)

print("\nActual class distribution:")
print(df["label"].value_counts().sort_index())


# -----------------------------------------
# 4. LOAD MODEL
# -----------------------------------------

print("\nLoading XLM-RoBERTa...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH)
)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print("Model loaded on:", DEVICE)


# -----------------------------------------
# 5. RUN VALIDATION IN BATCHES
# -----------------------------------------

results = []

print("\nRunning predictions...")

texts = df["text"].astype(str).tolist()
true_labels = df["label"].tolist()

for start in range(0, len(texts), BATCH_SIZE):

    batch_texts = texts[start:start + BATCH_SIZE]

    inputs = tokenizer(
        batch_texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    top_two = torch.topk(
        probabilities,
        k=2,
        dim=1
    )

    for i in range(len(batch_texts)):

        predicted_id = top_two.indices[i, 0].item()
        runner_up_id = top_two.indices[i, 1].item()

        confidence = (
            top_two.values[i, 0].item()
        )

        runner_up_confidence = (
            top_two.values[i, 1].item()
        )

        margin = confidence - runner_up_confidence

        actual_id = true_labels[start + i]

        correct = predicted_id == actual_id

        results.append({

            "ticket_text": batch_texts[i],

            "true_label": LABELS[actual_id],

            "predicted_label": LABELS[predicted_id],

            "runner_up_label": LABELS[runner_up_id],

            "confidence": confidence,

            "runner_up_confidence": runner_up_confidence,

            "margin": margin,

            "correct": correct

        })


# -----------------------------------------
# 6. SAVE VALIDATION PREDICTIONS
# -----------------------------------------

val_df = pd.DataFrame(results)

val_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nValidation predictions saved:")
print(OUTPUT_PATH)


# -----------------------------------------
# 7. OVERALL MODEL PERFORMANCE
# -----------------------------------------

actual = df["label"].to_numpy()

predicted = np.array([
    next(
        key for key, value in LABELS.items()
        if value == label
    )
    for label in val_df["predicted_label"]
])

accuracy = accuracy_score(actual, predicted)

macro_f1 = f1_score(
    actual,
    predicted,
    average="macro",
    zero_division=0
)

print("\n========== VALIDATION PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        actual,
        predicted,
        labels=list(LABELS.keys()),
        target_names=list(LABELS.values()),
        zero_division=0
    )
)


# -----------------------------------------
# 8. CONFIDENCE AND MARGIN ANALYSIS
# -----------------------------------------

confidence_thresholds = [
    0.50, 0.60, 0.65, 0.70,
    0.75, 0.80, 0.85, 0.90, 0.95
]

margin_thresholds = [
    0.05, 0.10, 0.15, 0.20,
    0.30, 0.40, 0.50, 0.60, 0.70
]

analysis_rows = []

for confidence_threshold in confidence_thresholds:

    for margin_threshold in margin_thresholds:

        # A ticket is auto-classified only when
        # BOTH conditions are satisfied.

        accepted = (
            (val_df["confidence"] >= confidence_threshold)
            &
            (val_df["margin"] >= margin_threshold)
        )

        accepted_df = val_df[accepted]

        count = len(accepted_df)

        if count == 0:
            continue

        auto_accuracy = accepted_df["correct"].mean()

        coverage = count / len(val_df)

        review_count = len(val_df) - count

        analysis_rows.append({

            "confidence_threshold": confidence_threshold,

            "margin_threshold": margin_threshold,

            "auto_accuracy": auto_accuracy,

            "auto_coverage": coverage,

            "auto_tickets": count,

            "human_review_tickets": review_count

        })


threshold_df = pd.DataFrame(analysis_rows)

threshold_df.to_csv(
    THRESHOLD_PATH,
    index=False
)

print("\n========== THRESHOLD ANALYSIS ==========")

print(
    threshold_df.sort_values(
        by=["auto_accuracy", "auto_coverage"],
        ascending=[False, False]
    ).head(20).to_string(index=False)
)

print("\nThreshold analysis saved:")
print(THRESHOLD_PATH)

print("\nVALIDATION ANALYSIS COMPLETED!")

