
import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client, Client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Supabase credentials missing from .env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)


# Insert a newly classified ticket
def insert_ticket(ticket_data):
    response = (
        supabase.table("tickets")
        .insert(ticket_data)
        .execute()
    )
    return response.data[0]


# Fetch all tickets
def get_all_tickets():
    response = (
        supabase.table("tickets")
        .select("*")
        .order("created_at", desc=True)
        .execute()
    )
    return response.data


# Fetch tickets awaiting human review
def get_pending_reviews():
    response = (
        supabase.table("tickets")
        .select("*")
        .eq("status", "Human_Review")
        .order("created_at", desc=True)
        .execute()
    )
    return response.data


# Resolve a ticket through human review

def resolve_ticket(ticket_id, corrected_category, reviewer="Admin"):
    response = supabase.rpc(
        "resolve_support_ticket",
        {
            "p_ticket_id": ticket_id,
            "p_corrected_category": corrected_category,
            "p_reviewer": reviewer
        }
    ).execute()

    return response.data


    if not ticket_response.data:
        raise ValueError("Ticket not found")

    ticket = ticket_response.data[0]

    if ticket["status"] != "Human_Review":
        raise ValueError("Ticket is not awaiting human review")

    review_data = {
        "ticket_id": ticket_id,
        "original_category": ticket["predicted_category"],
        "corrected_category": corrected_category,
        "reviewer": reviewer
    }

    review_response = (
        supabase.table("ticket_reviews")
        .insert(review_data)
        .execute()
    )

    supabase.table("tickets").update({
        "status": "Resolved"
    }).eq("id", ticket_id).execute()

    return {
        "ticket": ticket,
        "review": review_response.data[0]
    }
