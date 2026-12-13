import logging
import os
import time
from collections import defaultdict, deque
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from groq import APIError, APITimeoutError, Groq, RateLimitError
from pydantic import BaseModel, ConfigDict, Field

from rag import build_index
from service import log_request, run_ticket

LIMIT, WINDOW = 10, 60  # requests per client per minute
hits = defaultdict(deque)

if not os.getenv("GROQ_API_KEY"):
    raise SystemExit("GROQ_API_KEY is missing. Add it to your .env file.")
client = Groq(timeout=30, max_retries=2)
build_index()
app = FastAPI(title="TicketPilot")


class Ticket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    id: str = Field("API", max_length=40)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)
    email: Optional[str] = Field(None, max_length=200)
    order_id: Optional[str] = Field(None, max_length=40)


def fail(ticket, status, message):
    log_request({"ticket_id": ticket.id, "error": message})
    raise HTTPException(status, message)


@app.post("/triage")
def triage_endpoint(ticket: Ticket, request: Request):
    now = time.monotonic()
    recent = hits[request.client.host]
    while recent and now - recent[0] > WINDOW:
        recent.popleft()
    if len(recent) >= LIMIT:
        raise HTTPException(429, "Too many requests. Try again in a minute.")
    recent.append(now)

    try:
        return run_ticket(client, ticket.model_dump())
    except RateLimitError:
        fail(ticket, 429, "Model rate limit reached. Try again shortly.")
    except APITimeoutError:
        fail(ticket, 504, "The model took too long to respond.")
    except APIError:
        logging.exception("model API error")
        fail(ticket, 502, "The model service returned an error.")
    except Exception:
        logging.exception("triage failed")
        fail(ticket, 500, "Triage failed. Please route this ticket to a human.")
