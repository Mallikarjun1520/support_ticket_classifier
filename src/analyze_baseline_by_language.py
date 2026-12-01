
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

PREDICTIONS_FILE = "results/baseline_validation_predictions.parquet"
LANGUAGE_FILE = "results/language_audit_validation.csv"

pred = pd.read_parquet(PREDICTIONS_FILE)
lang = pd.read_csv(LANGUAGE_FILE)

# Join language labels to the baseline predictions
df = pred.merge(
    lang[["text", "detected_language"]],
    on="text",
    how="left",
    validate="one_to_one"
)

if df["detected_language"].isna().any():
    raise ValueError("Some predictions could not be matched to language labels.")

print("\nLANGUAGE-WISE BASELINE PERFORMANCE")
print("=" * 65)

summary = []

for language, group in df.groupby("detected_language"):
    y_true = group["label"]
    y_pred = group["predicted_label"]

    # Calculate macro-F1 only over categories present in this language group
    present_labels = sorted(y_true.unique())

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=present_labels,
        average="macro",
        zero_division=0
    )

    summary.append({
        "language": language,
        "tickets": len(group),
        "correct": int(group["correct"].sum()),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4)
    })

    print(
        f"\n{language.upper()} | Tickets: {len(group)}"
        f"\nAccuracy: {accuracy:.4f}"
        f"\nMacro-F1: {macro_f1:.4f}"
    )

    print("\nActual category distribution:")
    print(group["actual_category"].value_counts().to_string())

print("\n\nSUMMARY")
print("=" * 65)

summary_df = pd.DataFrame(summary).sort_values(
    "tickets", ascending=False
)

print(summary_df.to_string(index=False))

summary_df.to_csv(
    "results/baseline_language_performance.csv",
    index=False
)

print("\nSaved: results/baseline_language_performance.csv")

# Detailed report for major languages
for language in ["en", "pt", "de"]:
    group = df[df["detected_language"] == language]

    if len(group) == 0:
        continue

    print(f"\n\nDETAILED CLASSIFICATION REPORT: {language.upper()}")
    print("=" * 65)

    print(classification_report(
        group["label"],
        group["predicted_label"],
        labels=sorted(group["label"].unique()),
        target_names=[
            group.loc[group["label"] == label, "actual_category"].iloc[0]
            for label in sorted(group["label"].unique())
        ],
        zero_division=0
    ))
