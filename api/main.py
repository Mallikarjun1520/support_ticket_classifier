
from pathlib import Path
import csv
import time
import uuid
from datetime import datetime, timezone

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xlm_roberta"

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "predictions.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIDENCE_THRESHOLD = 65.0


MAX_LENGTH = 128


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Support Ticket Classifier API",
    description=(
        "An AI-powered IT support ticket classification "
        "and human-review system."
    ),
    version="1.0.0"
)


# --------------------------------------------------
# 3. LOAD MODEL AND TOKENIZER
# --------------------------------------------------

print(f"Loading model from: {MODEL_PATH}")
print(f"Using device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH)
)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# --------------------------------------------------
# 4. CATEGORY LABELS
# --------------------------------------------------

LABELS = {
    0: "Active Directory",
    1: "Computer-Services",
    2: "EOL",
    3: "Fileservice",
    4: "O365",
    5: "Software",
    6: "Support general"
}


# --------------------------------------------------
# 5. REQUEST MODEL
# --------------------------------------------------

class TicketRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="IT support ticket text"
    )


# --------------------------------------------------
# 6. CSV SCHEMA AND MIGRATION
# --------------------------------------------------

CSV_COLUMNS = [
    "ticket_id",
    "ticket_text",
    "predicted_label",
    "confidence",
    "margin",
    "runner_up_label",
    "runner_up_confidence",
    "status",
    "latency_ms",
    "timestamp"
]


def initialize_log_file():
    """
    Create the CSV log if it does not exist.

    If an older CSV schema exists, migrate its records
    into the new schema without deleting existing data.
    """

    if not LOG_FILE.exists():
        with open(
            LOG_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS
            )

            writer.writeheader()

        return

    with open(
        LOG_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        old_columns = reader.fieldnames or []
        old_rows = list(reader)

    if old_columns == CSV_COLUMNS:
        return

    print("Migrating existing prediction CSV...")

    temp_file = LOG_FILE.with_name(
        "predictions_migrating.csv"
    )

    with open(
        temp_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        writer.writeheader()

        for old_row in old_rows:

            new_row = {
                column: old_row.get(column, "")
                for column in CSV_COLUMNS
            }

            writer.writerow(new_row)

    temp_file.replace(LOG_FILE)

    print("CSV migration completed!")


initialize_log_file()


# --------------------------------------------------
# 7. LOG PREDICTION
# --------------------------------------------------

def log_prediction(
    ticket_id,
    ticket_text,
    predicted_label,
    confidence,
    margin,
    runner_up_label,
    runner_up_confidence,
    status,
    latency_ms
):

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    row = {
        "ticket_id": ticket_id,
        "ticket_text": ticket_text,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 2),
        "margin": round(margin, 2),
        "runner_up_label": runner_up_label,
        "runner_up_confidence": round(
            runner_up_confidence, 2
        ),
        "status": status,
        "latency_ms": round(latency_ms, 2),
        "timestamp": timestamp
    }

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        writer.writerow(row)


# --------------------------------------------------
# 8. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Support Ticket Classifier API is running!",
        "device": str(DEVICE),
        "model": "XLM-RoBERTa",
        "categories": len(LABELS)
    }


# --------------------------------------------------
# 9. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict(ticket: TicketRequest):

    start_time = time.perf_counter()

    # Tokenize ticket
    inputs = tokenizer(
        ticket.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    # Move tensors to model device
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Model inference
    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    # ----------------------------------------------
    # TOP-2 PROBABILITY EXTRACTION
    # ----------------------------------------------

    top_two = torch.topk(
        probabilities,
        k=2
    )

    top_two_probs = top_two.values
    top_two_indices = top_two.indices

    confidence = top_two_probs[0].item() * 100

    runner_up_confidence = (
        top_two_probs[1].item() * 100
    )

    predicted_class = top_two_indices[0].item()
    runner_up_class = top_two_indices[1].item()

    predicted_label = LABELS[predicted_class]
    runner_up_label = LABELS[runner_up_class]

    # Prediction margin in percentage points
    margin = confidence - runner_up_confidence

    # ----------------------------------------------
    # HUMAN REVIEW DECISION
    # ----------------------------------------------

    if (
        confidence < CONFIDENCE_THRESHOLD
        
    ):

        status = "Human_Review"

    else:

        status = "Auto_Classified"

    # ----------------------------------------------
    # LATENCY
    # ----------------------------------------------

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # ----------------------------------------------
    # TICKET ID
    # ----------------------------------------------

    ticket_id = str(uuid.uuid4())

    # ----------------------------------------------
    # SAVE PREDICTION
    # ----------------------------------------------

    log_prediction(
        ticket_id=ticket_id,
        ticket_text=ticket.text,
        predicted_label=predicted_label,
        confidence=confidence,
        margin=margin,
        runner_up_label=runner_up_label,
        runner_up_confidence=runner_up_confidence,
        status=status,
        latency_ms=latency_ms
    )

    # ----------------------------------------------
    # API RESPONSE
    # ----------------------------------------------

    return {
        "ticket_id": ticket_id,
        "ticket": ticket.text,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 2),
        "runner_up_label": runner_up_label,
        "runner_up_confidence": round(
            runner_up_confidence, 2
        ),
        "margin": round(margin, 2),
        "status": status,
        "latency_ms": round(latency_ms, 2),
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


# --------------------------------------------------
# 10. GET ALL TICKETS
# --------------------------------------------------

@app.get("/tickets")
def get_tickets():

    tickets = []

    if not LOG_FILE.exists():

        return {
            "total": 0,
            "tickets": []
        }

    with open(
        LOG_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            tickets.append(row)

    return {
        "total": len(tickets),
        "tickets": tickets
    }


# --------------------------------------------------
# 11. GET HUMAN REVIEW TICKETS
# --------------------------------------------------

@app.get("/tickets/review")
def get_review_tickets():

    review_tickets = []

    if not LOG_FILE.exists():

        return {
            "total": 0,
            "tickets": []
        }

    with open(
        LOG_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["status"] == "Human_Review":

                review_tickets.append(row)

    return {
        "total": len(review_tickets),
        "tickets": review_tickets
    }
