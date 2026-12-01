
import pandas as pd

pred = pd.read_parquet(
    "results/baseline_validation_predictions.parquet"
)

lang = pd.read_csv(
    "results/language_audit_validation.csv"
)

df = pred.merge(
    lang[["text", "detected_language"]],
    on="text",
    how="left",
    validate="one_to_one"
)

errors = df[
    (df["detected_language"].isin(["pt", "de"])) &
    (~df["correct"])
].copy()

for language in ["pt", "de"]:
    group = errors[errors["detected_language"] == language]

    print(f"\n{'=' * 75}")
    print(f"{language.upper()} MISCLASSIFICATIONS — {len(group)}")
    print("=" * 75)

    for _, row in group.iterrows():
        print(f"\nTicket: {row['text']}")
        print(f"Actual: {row['actual_category']}")
        print(f"Predicted: {row['predicted_category']}")
        print(f"Confidence: {row['confidence']:.3f}")
        print(f"Confidence margin: {row['confidence_margin']:.3f}")
        print("-" * 60)

errors.to_csv(
    "results/multilingual_validation_errors.csv",
    index=False
)

print("\nSaved: results/multilingual_validation_errors.csv")
