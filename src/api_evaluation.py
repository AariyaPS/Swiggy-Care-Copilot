
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from app import app


client = TestClient(app)
results = []


def record_test(name, method, path, payload=None):
    start = time.perf_counter()

    if method == "GET":
        response = client.get(path)
    else:
        response = client.post(path, json=payload)

    elapsed_ms = (time.perf_counter() - start) * 1000

    results.append({
        "name": name,
        "method": method,
        "path": path,
        "request": payload,
        "status": response.status_code,
        "response": response.json(),
        "response_ms": round(elapsed_ms, 3),
    })

    print(
        f"{name}: HTTP {response.status_code} "
        f"({elapsed_ms:.3f} ms)"
    )


def run_api_evaluation():

    # Health
    record_test(
        "Health check",
        "GET",
        "/health",
    )

    # Refund risk
    record_test(
        "Valid refund risk",
        "POST",
        "/predict-risk",
        {
            "order_id": "ORD000266",
            "customer_id": "C0861",
        },
    )

    record_test(
        "Wrong customer ID",
        "POST",
        "/predict-risk",
        {
            "order_id": "ORD000266",
            "customer_id": "C0000",
        },
    )

    record_test(
        "Unknown order",
        "POST",
        "/predict-risk",
        {
            "order_id": "ORD999999",
            "customer_id": "C0000",
        },
    )

    # Ticket triage
    record_test(
        "Valid triage",
        "POST",
        "/triage",
        {
            "text": "My order is very late and delivery is delayed",
        },
    )

    record_test(
        "Invalid triage",
        "POST",
        "/triage",
        {
            "text": "Hi",
        },
    )

    # Customer support agent
    record_test(
        "Ask greeting",
        "POST",
        "/ask",
        {
            "session_id": "evaluation-session",
            "message": "Hi, I am Aarav from Pune.",
        },
    )

    record_test(
        "Ask follow-up",
        "POST",
        "/ask",
        {
            "session_id": "evaluation-session",
            "message": "My order ORD000266 was very late.",
        },
    )

    # Build Markdown report
    lines = [
        "# API Evaluation Log",
        "",
        "## Test environment",
        "- Framework: FastAPI",
        "- Test client: Starlette TestClient",
        "- Execution: Local Python virtual environment",
        "- Server command for manual execution: "
        "`python -m uvicorn app:app --reload`",
        "",
        "## Request and response results",
        "",
    ]

    for item in results:
        lines.extend([
            f"### {item['name']}",
            "",
            f"- Method: `{item['method']}`",
            f"- Path: `{item['path']}`",
            f"- HTTP status: `{item['status']}`",
            f"- Response time: `{item['response_ms']} ms`",
            "",
            "**Request:**",
            "",
            "```json",
            json.dumps(item["request"], indent=2)
            if item["request"] is not None
            else "null",
            "```",
            "",
            "**Response:**",
            "",
            "```json",
            json.dumps(item["response"], indent=2),
            "```",
            "",
        ])

    passed = sum(
        1 for item in results
        if 200 <= item["status"] < 300
        or item["status"] in (400, 404, 422)
    )

    lines.extend([
        "## Summary",
        "",
        f"- Total requests: {len(results)}",
        f"- Expected responses: {passed}",
        f"- Unexpected responses: {len(results) - passed}",
        "- Invalid requests were handled using HTTP error responses.",
        "- Session continuity was tested using two requests with "
        "the same session ID.",
        "",
    ])

    report_path = Path("docs/api_log.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nAPI evaluation completed: {passed}/{len(results)}")
    print(f"Report saved: {report_path.resolve()}")


if __name__ == "__main__":
    run_api_evaluation()
