"""One code path for both the API and the eval script."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from agent import triage

LOG_FILE = Path(__file__).parent / "triage.log"
CATEGORIES = {"billing", "shipping", "bug", "other"}
POLICY_WORDS = re.compile(
    r"refund|return|cancel|charge|payment|money|warranty|polic|ship|deliver|open",
    re.I)
UNCOVERED_TOPICS = ("warranty", "guarantee", "discount", "coupon", "price match")
POLICY_TEXT = " ".join(
    p.read_text() for p in (Path(__file__).parent / "policies").glob("*.txt")).lower()
SAFE_REPLY = ("Thanks for contacting us. A team member will review your request "
              "and follow up.")


def parse(answer):
    def field(name):
        match = re.search(rf"^{name}:\s*(.*)$", answer, re.M)
        return match.group(1).strip() if match else ""

    reply = re.search(r"REPLY:\s*(.*?)(?=\nSOURCES:|\Z)", answer, re.S)
    return {
        "category": field("CATEGORY").lower(),
        "confidence": field("CONFIDENCE").lower(),
        "reply": reply.group(1).strip() if reply else "",
        "sources": re.findall(r"\w+\.txt#\d+", field("SOURCES")),
    }


def guardrail(ticket, parsed, used, retrieved):
    """Return why this draft must not be used as is, or None."""
    if parsed["category"] not in CATEGORIES or not parsed["reply"]:
        return "unreadable agent output"
    asked = f"{ticket['subject']} {ticket['body']}".lower()
    for topic in UNCOVERED_TOPICS:
        if topic in asked and topic not in POLICY_TEXT:
            return f"no policy document covers {topic}"
    if parsed["confidence"].startswith("low"):
        return "low confidence"
    text = f"{ticket['subject']} {ticket['body']}"
    if not used and POLICY_WORDS.search(text):
        return "policy-related ticket answered with no tool calls"
    if set(parsed["sources"]) - retrieved:
        return "cited a policy chunk it never retrieved"
    return None


def log_request(entry):
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with LOG_FILE.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def run_ticket(client, ticket, max_rounds=7):
    retrieved = set()
    answer, used = triage(client, ticket, max_rounds, retrieved)
    parsed = parse(answer or "")
    reason = guardrail(ticket, parsed, used, retrieved)
    if reason:
        parsed["reply"], parsed["sources"] = SAFE_REPLY, []
        if parsed["category"] not in CATEGORIES:
            parsed["category"] = "other"
        if "escalate_to_human" not in used:
            used.append("escalate_to_human")
    result = {
        "ticket_id": ticket["id"],
        "category": parsed["category"],
        "reply": parsed["reply"],
        "sources": parsed["sources"],
        "tools_used": used,
        "retrieved": sorted(retrieved),
        "escalated": "escalate_to_human" in used,
        "guardrail": reason,
    }
    log_request({k: result[k] for k in
                 ("ticket_id", "category", "tools_used", "escalated", "guardrail")})
    return result
