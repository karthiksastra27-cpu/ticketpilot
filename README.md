# TicketPilot, Week 1: First Tool Call

## What is a tool call?
The model is given a description of a Python function. Instead of answering
directly, it can reply with the function's name and arguments. It does not run
anything itself: this script runs the function, sends the result back, and the
model then writes the final answer from that result.

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then paste your Groq key into .env
python main.py "What's the status of order A123?"
python main.py "Where is order Z999?"
```
