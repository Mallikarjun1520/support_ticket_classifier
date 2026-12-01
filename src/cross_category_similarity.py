
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path("data/synthetic")

FILES = {
    "Active Directory": [
        "support_tickets_AD_batch1.parquet",
        "support_tickets_AD_batch2.parquet",
        "support_tickets_AD_batch3.parquet",
        "support_tickets_AD_batch4.parquet",
    ],
    "Computer-Services": [
        "support_tickets_CS_batch1.parquet",
        "support_tickets_CS_batch2.parquet",
        "support_tickets_CS_batch3.parquet",
    ],
    "EOL": ["EOL_synthetic_270.parquet"],
    "Fileservice": ["FILESERVICE_synthetic_270.parquet"],
    "O365": ["O365_synthetic_270.parquet"],
    "Software": ["support_tickets_Software_batch_full.parquet"],
    "Support general": [
        "support_tickets_SupportGeneral_batch_full.parquet"
    ],
}

frames = []

for category, filenames in FILES.items():
    for filename in filenames:
        path = ROOT / filename

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path)

        if not (df["category"] == category).all():
            raise ValueError(f"Incorrect category in {filename}")

        frames.append(df[["text", "category", "scenario_id"]])

data = pd.concat(frames, ignore_index=True)
data = data.drop_duplicates(subset="text").reset_index(drop=True)

print("Total unique tickets:", len(data))
print("Categories:", data["category"].nunique())

# Convert ticket text into TF-IDF features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)

X = vectorizer.fit_transform(data["text"].astype(str))

categories = sorted(data["category"].unique())
all_results = []

print("\n========== CROSS-CATEGORY SIMILARITY ==========\n")

for i, category_a in enumerate(categories):
    idx_a = data.index[data["category"] == category_a].tolist()

    for category_b in categories[i + 1:]:
        idx_b = data.index[data["category"] == category_b].tolist()

        scores = cosine_similarity(X[idx_a], X[idx_b])

        # Find the five most similar pairs for this category pair
        flat_indices = scores.flatten()
        top_indices = flat_indices.argsort()[-5:][::-1]

        for flat_idx in top_indices:
            row_a, row_b = divmod(flat_idx, len(idx_b))
            score = scores[row_a, row_b]

            all_results.append({
                "category_a": category_a,
                "category_b": category_b,
                "similarity": round(float(score), 4),
                "ticket_a": data.iloc[idx_a[row_a]]["text"],
                "ticket_b": data.iloc[idx_b[row_b]]["text"],
            })

results = pd.DataFrame(all_results)
results = results.sort_values(
    "similarity", ascending=False
).reset_index(drop=True)

print("TOP 35 MOST SIMILAR CROSS-CATEGORY PAIRS\n")

for i, row in results.head(35).iterrows():
    print(f"\nPAIR {i + 1}")
    print(f"Categories: {row['category_a']} vs {row['category_b']}")
    print(f"Similarity: {row['similarity']}")
    print("Ticket A:", row["ticket_a"])
    print("Ticket B:", row["ticket_b"])
    print("-" * 70)

print("\nAUDIT COMPLETED")
