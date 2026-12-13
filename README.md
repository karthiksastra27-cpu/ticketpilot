# TicketPilot: Support Ticket Triage Agent

## Week 2: multi-tool agent
`agent.py` reads each ticket in `tickets.json`, calls tools to gather context,
then prints a category and a draft reply.

| Tool | Purpose |
|---|---|
| `classify_ticket_category` | Keyword-based category hint |
| `lookup_order_status` | Order status from sample data |
| `check_refund_eligibility` | Cancelled, or delivered within 30 days |
| `escalate_to_human` | Flags unclear or sensitive tickets |

**Loop:** the model is called, requested tools run, results go back, and this
repeats until it replies without a tool call. It is capped at 5 tool rounds and
logs a warning if the cap is hit.

```bash
pip install -r requirements.txt   # GROQ_API_KEY goes in .env
python agent.py                   # all tickets
python agent.py --ticket T02      # one ticket
python agent.py --ticket T15 --max-rounds 1   # test the safety cap
```

## Week 1: first tool call
`python main.py "What's the status of order A123?"`
