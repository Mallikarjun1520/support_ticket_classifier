import pandas as pd

df = pd.read_csv("results/multilingual_validation_errors.csv")

review = df[
    [
        "text",
        "detected_language",
        "actual_category",
        "predicted_category",
        "confidence",
        "confidence_margin"
    ]
].copy()

review["review_decision"] = ""
review["review_notes"] = ""

review.to_excel(
    "results/multilingual_manual_review.xlsx",
    index=False
)

print("Created results/multilingual_manual_review.xlsx")
print(f"Tickets to review: {len(review)}")
