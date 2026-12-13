import json
import os
import sys

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

ORDERS = {
    "A123": {"status": "shipped", "eta": "2026-12-16"},
    "A124": {"status": "processing", "eta": "2026-12-19"},
    "B200": {"status": "delivered", "delivered_on": "2026-12-10"},
    "B201": {"status": "cancelled"},
    "C310": {"status": "out for delivery", "eta": "2026-12-13"},
}


def lookup_order_status(order_id: str) -> dict:
    order_id = order_id.strip().upper()
    order = ORDERS.get(order_id)
    if order is None:
        return {"order_id": order_id, "error": "not found"}
    return {"order_id": order_id, **order}


TOOLS = [{
    "type": "function",
    "function": {
        "name": "lookup_order_status",
        "description": "Look up the current shipping status of an order by its ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID, e.g. A123"}
            },
            "required": ["order_id"],
        },
    },
}]

AVAILABLE = {"lookup_order_status": lookup_order_status}


def run_tool(name: str, arguments: str) -> dict:
    if name not in AVAILABLE:
        return {"error": f"unknown tool: {name}"}
    try:
        return AVAILABLE[name](**json.loads(arguments))
    except (json.JSONDecodeError, TypeError, AttributeError) as e:
        return {"error": f"bad arguments: {e}"}


def ask(client, question: str) -> str:
    messages = [
        {"role": "system", "content": (
            "You are a support assistant. Use the tool for order information. "
            "Never guess. If an order is not found, say so."
        )},
        {"role": "user", "content": question},
    ]

    for _ in range(5):  # safety limit on tool rounds
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
        )
        print("\n--- RAW RESPONSE ---")
        print(response.model_dump_json(indent=2))

        message = response.choices[0].message
        if not message.tool_calls:
            return message.content

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [c.model_dump() for c in message.tool_calls],
        })
        for call in message.tool_calls:
            result = run_tool(call.function.name, call.function.arguments)
            print(f"\n[tool] {call.function.name}({call.function.arguments}) -> {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.function.name,
                "content": json.dumps(result),
            })

    return "Stopped: too many tool calls."


if __name__ == "__main__":
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is missing. Add it to your .env file.")
    question = " ".join(sys.argv[1:]) or "What's the status of order A123?"
    print("\n=== FINAL ANSWER ===\n" + ask(Groq(), question))
