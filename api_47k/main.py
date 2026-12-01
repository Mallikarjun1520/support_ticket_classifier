
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time

from api_47k.model_loader import predict_ticket
from api_47k.schemas import (
    TicketRequest,
    TicketResponse,
    TicketReviewUpdate
)
from api_47k.database import (
    insert_ticket,
    get_all_tickets,
    get_pending_reviews,
    resolve_ticket,
    supabase
)

# Application setup
app = FastAPI(
    title="IT Support Ticket Classifier",
    description="Eight-category ticket classification using XLM-RoBERTa",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Restrict before deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIDENCE_THRESHOLD = 65.0

ALLOWED_CATEGORIES = {
    "Access",
    "Administrative rights",
    "HR Support",
    "Hardware",
    "Internal Project",
    "Miscellaneous",
    "Purchase",
    "Storage"
}


@app.get("/")
def home():
    return {
        "message": "IT Support Ticket Classifier API",
        "model": "XLM-RoBERTa 47K",
        "database": "Supabase",
        "status": "running"
    }


@app.get("/health")
def health():
    try:
        supabase.table("tickets").select("id").limit(1).execute()
        database_status = "connected"
    except Exception:
        database_status = "disconnected"

    return {
        "status": "healthy" if database_status == "connected" else "degraded",
        "model_loaded": True,
        "database": database_status
    }


# Predict and store ticket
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

        ticket_data = {
            "ticket_text": request.text,
            "predicted_category": best["label"],
            "confidence": best["confidence"],
            "runner_up_category": runner_up["label"] if runner_up else None,
            "runner_up_confidence": runner_up["confidence"] if runner_up else None,
            "status": status,
            "latency_ms": latency
        }

        saved_ticket = insert_ticket(ticket_data)

        return TicketResponse(
            ticket_id=str(saved_ticket["id"]),
            predicted_category=best["label"],
            confidence=best["confidence"],
            runner_up=runner_up,
            status=status,
            latency_ms=latency
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# Fetch tickets with their review information
@app.get("/tickets")
def get_tickets():

    try:
        tickets = get_all_tickets()

        if not tickets:
            return []

        reviews_response = (
            supabase.table("ticket_reviews")
            .select("*")
            .execute()
        )

        reviews_by_ticket = {
            review["ticket_id"]: review
            for review in reviews_response.data
        }

        results = []

        for ticket in tickets:
            review = reviews_by_ticket.get(ticket["id"])

            results.append({
                "ticket_id": str(ticket["id"]),
                "ticket_text": ticket["ticket_text"],
                "predicted_category": ticket["predicted_category"],
                "confidence": ticket["confidence"],
                "runner_up_category": ticket["runner_up_category"],
                "runner_up_confidence": ticket["runner_up_confidence"],
                "status": ticket["status"],
                "latency_ms": ticket["latency_ms"],
                "timestamp": ticket["created_at"],
                "corrected_category": (
                    review["corrected_category"] if review else None
                ),
                "reviewer": review["reviewer"] if review else None,
                "reviewed_at": review["reviewed_at"] if review else None
            })

        return results

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve tickets: {str(error)}"
        )


# Fetch pending human-review tickets
@app.get("/tickets/review")
def get_review_tickets():

    try:
        tickets = get_pending_reviews()

        return [
            {
                "ticket_id": str(ticket["id"]),
                "ticket_text": ticket["ticket_text"],
                "predicted_category": ticket["predicted_category"],
                "confidence": ticket["confidence"],
                "runner_up_category": ticket["runner_up_category"],
                "runner_up_confidence": ticket["runner_up_confidence"],
                "status": ticket["status"],
                "latency_ms": ticket["latency_ms"],
                "timestamp": ticket["created_at"]
            }
            for ticket in tickets
        ]

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve review tickets: {str(error)}"
        )


# Human review and resolution
@app.put("/tickets/{ticket_id}/review")
def review_ticket(ticket_id: str, review: TicketReviewUpdate):

    if review.corrected_category not in ALLOWED_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail="Invalid ticket category"
        )

    try:
        result = resolve_ticket(
            ticket_id=ticket_id,
            corrected_category=review.corrected_category,
            reviewer=review.reviewer
        )

        original_category = result["original_category"]

        return {
            "message": "Ticket reviewed successfully",
            "ticket_id": ticket_id,
            "original_category": original_category,
            "corrected_category": review.corrected_category,
            "status": "Resolved"
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Review failed: {str(error)}"
        )
