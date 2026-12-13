# TicketPilot: Support Ticket Triage Agent

An LLM agent (Groq) that reads support tickets, calls tools to gather context
and drafts a reply for human review.

## Tools
| Tool | Purpose |
|---|---|
| `classify_ticket_category` | Keyword-based category hint |
| `lookup_order_status` | Order status from sample data |
| `check_refund_eligibility` | Cancelled, or delivered within 30 days |
| `search_policy_docs` | Retrieves policy chunks |
| `escalate_to_human` | Flags tickets needing a person |

## Policy knowledge base (Week 3)
The files in `policies/` are split into paragraph-based chunks (up to 60 words,
as the sample documents are short), embedded locally with `bge-small-en-v1.5`
via fastembed, and cached in `policy_cache.json` keyed by a hash of model and
chunk. `search_policy_docs` ranks chunks by cosine similarity.

Retrieval is a tool inside the same loop, so the model decides when to call it.
Replies end with a `SOURCES:` line, and the script warns if a cited chunk was
never retrieved. It does not check that the reply matches the chunk text.

## Run
```bash
pip install -r requirements.txt   # GROQ_API_KEY goes in .env
python agent.py                   # all tickets
python agent.py --ticket T02      # one ticket
```
The tool loop is capped at 7 rounds (`--max-rounds`).
