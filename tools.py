from datetime import date

from rag import search_policy_docs

ORDERS = {
    "A123": {"status": "shipped", "eta": "2026-12-16"},
    "A124": {"status": "processing", "eta": "2026-12-19"},
    "B200": {"status": "delivered", "delivered_on": "2026-12-10"},
    "B201": {"status": "cancelled"},
    "C310": {"status": "out for delivery", "eta": "2026-12-13"},
    "D400": {"status": "delivered", "delivered_on": "2026-10-01"},
}


def lookup_order_status(order_id: str) -> dict:
    order_id = order_id.strip().upper()
    if order_id not in ORDERS:
        return {"order_id": order_id, "error": "not found"}
    return {"order_id": order_id, **ORDERS[order_id]}


def classify_ticket_category(text: str) -> dict:
    keywords = {
        "billing": ["refund", "charge", "payment", "invoice", "money"],
        "shipping": ["ship", "deliver", "track", "arrive", "package"],
        "bug": ["error", "crash", "bug", "login", "not working"],
    }
    text = text.lower()
    scores = {cat: sum(w in text for w in words) for cat, words in keywords.items()}
    best = max(scores, key=scores.get)
    return {"category": best if scores[best] else "other"}


def check_refund_eligibility(order_id: str) -> dict:
    order = lookup_order_status(order_id)
    if "error" in order:
        return {**order, "eligible": False}
    if order["status"] == "cancelled":
        eligible, reason = True, "order was cancelled"
    elif order["status"] == "delivered":
        days = (date.today() - date.fromisoformat(order["delivered_on"])).days
        eligible, reason = days <= 30, f"delivered {days} days ago, limit is 30"
    else:
        eligible, reason = False, "order has not been delivered yet"
    return {"order_id": order["order_id"], "eligible": eligible, "reason": reason}


def escalate_to_human(reason: str) -> dict:
    return {"escalated": True, "reason": reason}


def _tool(name, description, param, param_description):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {param: {"type": "string", "description": param_description}},
            "required": [param],
        },
    }}


TOOLS = [
    _tool("classify_ticket_category",
          "Suggest a ticket category (billing, shipping, bug, other) by keywords.",
          "text", "Ticket subject and body"),
    _tool("lookup_order_status",
          "Look up the current shipping status of an order by its ID.",
          "order_id", "Order ID, e.g. A123"),
    _tool("check_refund_eligibility",
          "Check whether an order can be refunded. Use for refund or money-back requests. NOT for double or wrong charges: use escalate_to_human for those.",
          "order_id", "Order ID, e.g. A123"),
    _tool("escalate_to_human",
          "Hand the ticket to a human when it is unclear, sensitive or outside your tools.",
          "reason", "Why a human is needed"),
    {"type": "function", "function": {
        "name": "search_policy_docs",
        "description": "Search company policy documents. Call before stating any "
                       "refund, shipping, deadline, billing, warranty or other rule.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What rule you need"},
                "top_k": {"type": "integer", "description": "Chunks to return, default 3"},
            },
            "required": ["query"],
        },
    }},
]

AVAILABLE = {f.__name__: f for f in (
    lookup_order_status, classify_ticket_category,
    check_refund_eligibility, escalate_to_human, search_policy_docs)}
