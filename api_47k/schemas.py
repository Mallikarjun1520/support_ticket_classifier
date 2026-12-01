
from pydantic import BaseModel, Field
from typing import List, Optional


class TicketRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=5,
        description="Customer support ticket text"
    )


class PredictionResult(BaseModel):
    label: str
    confidence: float


class TicketResponse(BaseModel):
    ticket_id: str
    predicted_category: str
    confidence: float
    runner_up: Optional[PredictionResult]
    status: str
    latency_ms: float

class TicketReviewUpdate(BaseModel):
    corrected_category: str
    reviewer: str = "Admin"
