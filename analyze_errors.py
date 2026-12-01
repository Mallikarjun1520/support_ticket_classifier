
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

df = pd.read_csv("results/validation_predictions.csv")

labels = [
    "Active Directory",
    "Computer-Services",
    "EOL",
    "Fileservice",
    "O365",
    "Software",
    "Support general"
]

# Confusion matrix
cm = confusion_matrix(
    df["true_label"],
    df["predicted_label"],
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual: {x}" for x in labels],
    columns=[f"Predicted: {x}" for x in labels]
)

print("\n========== CONFUSION MATRIX ==========")
print(cm_df)

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    df["true_label"],
    df["predicted_label"],
    labels=labels,
    zero_division=0
))

# Most common misclassification pairs
errors = df[df["correct"] == False]

print("\n========== TOP MISCLASSIFICATION PAIRS ==========")

pairs = (
    errors.groupby(["true_label", "predicted_label"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print(pairs.head(15).to_string(index=False))

# Save results
cm_df.to_csv("results/confusion_matrix.csv", index=True)
pairs.to_csv("results/misclassification_pairs.csv", index=False)

print("\nAnalysis saved successfully!")
