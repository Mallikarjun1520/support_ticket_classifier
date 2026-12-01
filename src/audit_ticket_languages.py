
import pandas as pd
from langdetect import detect, DetectorFactory
from collections import Counter

# Make language detection reproducible
DetectorFactory.seed = 42

FILES = {
    "Real Training": "data/processed/train_final.parquet",
    "Validation": "data/processed/validation_real.parquet",
    "Test": "data/processed/real_test_option_a.parquet",
}

def detect_language(text):
    try:
        if not isinstance(text, str) or len(text.strip()) < 15:
            return "unknown"
        return detect(text)
    except Exception:
        return "unknown"

for dataset_name, file_path in FILES.items():
    df = pd.read_parquet(file_path)

    # Only audit genuine tickets, not AI-generated English tickets
    if "source_type" in df.columns:
        df = df[
            df["source_type"].astype(str).str.lower().isin(
                ["real", "original"]
            )
        ]

    df = df.copy()
    df["detected_language"] = df["text"].apply(detect_language)

    print(f"\n{'=' * 50}")
    print(f"{dataset_name} — {len(df)} real tickets")
    print("=" * 50)

    counts = df["detected_language"].value_counts()

    for language, count in counts.items():
        percentage = count / len(df) * 100
        print(f"{language:12} {count:4} tickets ({percentage:5.1f}%)")

    print("\nLanguage distribution by category:")
    print(
        pd.crosstab(
            df["category"],
            df["detected_language"]
        ).to_string()
    )

    # Save audit results separately
    output_path = (
        f"results/language_audit_"
        f"{dataset_name.lower().replace(' ', '_')}.csv"
    )
    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
