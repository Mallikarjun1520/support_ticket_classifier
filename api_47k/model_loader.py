
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "xlm_roberta_47k"

# Device selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer and model once when the API starts
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_DIR)
)

model.to(DEVICE)
model.eval()

# Load label mapping
with open(MODEL_DIR / "label_mapping.json", "r", encoding="utf-8") as file:
    label_mapping = json.load(file)

# Normalize mapping to integer IDs
id2label = {
    int(key): value
    for key, value in model.config.id2label.items()
}

def predict_ticket(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    top_results = torch.topk(probabilities, k=2)

    predictions = []

    for score, class_id in zip(
        top_results.values.tolist(),
        top_results.indices.tolist()
    ):
        predictions.append({
            "label": id2label[class_id],
            "confidence": round(score * 100, 2)
        })

    return predictions
