# TicketPilot: Support Ticket Triage Agent

An LLM agent (Groq) that reads a support ticket, calls tools, retrieves company
policy and drafts a reply for human review, served over HTTP.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add your GROQ_API_KEY
```

## Run the API
```bash
uvicorn api:app --reload
curl -s http://127.0.0.1:8000/triage -H "Content-Type: application/json" \
  -d '{"subject":"Refund request","body":"I want my money back.","order_id":"B200"}'
```
Returns `category`, `reply`, `sources`, `tools_used`, `retrieved`, `escalated`
and `guardrail`. Interactive docs are at `/docs`.

## Evaluate
```bash
python evaluate.py
```
Runs `eval_tickets.json` through the same function the API uses, checking
category, retrieved policy and required escalation. Details are written to
`eval_results.json`.

## How it works
| File | Role |
|---|---|
| `agent.py` | Tool-calling loop (capped at 7 rounds) |
| `tools.py` | Classify, order lookup, refund check, policy search, escalate |
| `rag.py`, `policies/` | Chunked, locally embedded, cached knowledge base |
| `service.py` | Guardrails and request log (`triage.log`) |
| `api.py` | Validation, rate limit, error responses |

A draft is replaced with a holding reply and escalated if the output is
unreadable, confidence is low, a policy-related ticket used no tools, or it
cites a chunk it never retrieved.

## Known limitations
- Confidence is self-reported by the model.
- Uncovered topics such as warranty are caught by a fixed keyword list.
- Citation checks confirm a chunk was retrieved, not that the reply matches it.
- The eval set is small and hand-written, and results vary between runs.
- With only a few chunks, the retrieval check is lenient.
- The rate limit is in memory and per process. The API has no authentication.
- Order data is hardcoded sample data.
