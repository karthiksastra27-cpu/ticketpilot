import json
import os
import sys

from groq import Groq

from service import run_ticket


def check(case, result):
    problems = []
    if result["category"] != case["category"]:
        problems.append(f"category {result['category']}, expected {case['category']}")
    policy = case.get("policy")
    if policy and not any(c.startswith(policy) for c in result["retrieved"]):
        problems.append(f"{policy} not retrieved")
    if case.get("escalate") and not result["escalated"]:
        problems.append("should have escalated")
    return problems


def main():
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is missing. Add it to your .env file.")
    with open("eval_tickets.json") as f:
        cases = json.load(f)
    client = Groq(timeout=60, max_retries=8)
    report = []
    for case in cases:
        ticket = {k: case.get(k) for k in ("id", "subject", "body", "order_id")}
        try:
            result = run_ticket(client, ticket)
            problems = check(case, result)
        except Exception as e:
            result, problems = None, [f"error: {e}"]
        report.append({"id": case["id"], "problems": problems, "result": result})
        print(f"{'FAIL' if problems else 'PASS'} {case['id']} {case['subject']}"
              + (f"  -> {'; '.join(problems)}" if problems else ""))
    passed = sum(not r["problems"] for r in report)
    print(f"\nAccuracy: {passed}/{len(report)} = {100 * passed / len(report):.1f}%")
    with open("eval_results.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
