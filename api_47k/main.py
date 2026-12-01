
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from datetime import datetime
import csv
import uuid
import time

from api_47k.model_loader import predict_ticket
from api_47k.schemas import TicketRequest, TicketResponse
from api_47k.schemas import (
    TicketRequest,
    TicketResponse,
    TicketReviewUpdate
)

# Application setup
app = FastAPI(
    title="IT Support Ticket Classifier",
    description="Eight-category ticket classification using XLM-RoBERTa",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this when deploying
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
CONFIDENCE_THRESHOLD = 65.0

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "tickets_47k.csv"

CSV_FIELDS = [
    "ticket_id",
    "ticket_text",
    "predicted_category",
    "confidence",
    "runner_up_category",
    "runner_up_confidence",
    "status",
    "latency_ms",
    "timestamp"
]


def log_ticket(record):
    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


@app.get("/")
def home():
    return {
        "message": "IT Support Ticket Classifier API",
        "model": "XLM-RoBERTa 47K",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict", response_model=TicketResponse)
def classify_ticket(request: TicketRequest):

    try:
        start_time = time.perf_counter()

        predictions = predict_ticket(request.text)

        latency = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        best = predictions[0]
        runner_up = predictions[1] if len(predictions) > 1 else None

        status = (
            "Human_Review"
            if best["confidence"] < CONFIDENCE_THRESHOLD
            else "Auto_Classified"
        )

        ticket_id = str(uuid.uuid4())

        response = TicketResponse(
            ticket_id=ticket_id,
            predicted_category=best["label"],
            confidence=best["confidence"],
            runner_up=runner_up,
            status=status,
            latency_ms=latency
        )

        log_ticket({
            "ticket_id": ticket_id,
            "ticket_text": request.text,
            "predicted_category": best["label"],
            "confidence": best["confidence"],
            "runner_up_category": runner_up["label"] if runner_up else "",
            "runner_up_confidence": runner_up["confidence"] if runner_up else "",
            "status": status,
            "latency_ms": latency,
            "timestamp": datetime.now().isoformat()
        })

        return response

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


@app.get("/tickets")
def get_tickets():

    if not LOG_FILE.exists():
        return []

    with open(LOG_FILE, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@app.get("/tickets/review")
def get_review_tickets():

    if not LOG_FILE.exists():
        return []

    with open(LOG_FILE, "r", encoding="utf-8") as file:
        tickets = list(csv.DictReader(file))

    return [
        ticket for ticket in tickets
        if ticket["status"] == "Human_Review"
    ]

@app.put("/tickets/{ticket_id}/review")
def review_ticket(ticket_id: str, review: TicketReviewUpdate):

    allowed_categories = {
        "Access",
        "Administrative rights",
        "HR Support",
        "Hardware",
        "Internal Project",
        "Miscellaneous",
        "Purchase",
        "Storage"
    }

    if review.corrected_category not in allowed_categories:
        raise HTTPException(
            status_code=400,
            detail="Invalid ticket category"
        )

    if not LOG_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )

    with open(LOG_FILE, "r", newline="", encoding="utf-8") as file:
        tickets = list(csv.DictReader(file))

    ticket = next(
        (t for t in tickets if t["ticket_id"] == ticket_id),
        None
    )

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )

    if ticket["status"] != "Human_Review":
        raise HTTPException(
            status_code=400,
            detail="Only pending human-review tickets can be reviewed"
        )

    ticket["corrected_category"] = review.corrected_category
    ticket["reviewer"] = review.reviewer
    ticket["reviewed_at"] = datetime.now().isoformat()
    ticket["status"] = "Resolved"

    fields = list(dict.fromkeys(
        key for row in tickets for key in row
    ))

    with open(LOG_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(tickets)

    return {
        "message": "Ticket reviewed successfully",
        "ticket_id": ticket_id,
        "original_category": ticket["predicted_category"],
        "corrected_category": ticket["corrected_category"],
        "status": ticket["status"]
    }
