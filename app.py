
from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.tools import get_order_details, predict_refund_risk
from src.text import classify_ticket
from src.agent import SupportAgent


app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Refund risk prediction, ticket triage, and policy-aware customer support.",
    version="1.0.0",
)


# Each session maintains its own conversation memory.
session_agents: Dict[str, SupportAgent] = {}


# -----------------------------
# Request Models
# -----------------------------

class PredictRiskRequest(BaseModel):
    order_id: str = Field(
        ...,
        pattern=r"^ORD\d{6}$",
        description="Order ID, for example ORD000266",
    )
    customer_id: str = Field(
        ...,
        min_length=1,
        description="Customer ID associated with the order",
    )


class TriageRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        max_length=2000,
    )


class AskRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=100,
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )


# -----------------------------
# 1. Health Endpoint
# -----------------------------

@app.get("/health")
def health_check():
    return {
        "success": True,
        "status": "healthy",
        "service": "Swiggy Care Copilot API",
        "version": "1.0.0",
    }


# -----------------------------
# 2. Refund Risk Prediction
# -----------------------------

@app.post("/predict-risk")
def predict_risk(request: PredictRiskRequest):

    order = get_order_details(request.order_id)

    if not order.get("success"):
        raise HTTPException(
            status_code=404,
            detail=f"Order {request.order_id} was not found.",
        )

    if order.get("customer_id") != request.customer_id:
        raise HTTPException(
            status_code=400,
            detail="Customer ID does not match the supplied order.",
        )

    result = predict_refund_risk(request.order_id)

    if not result.get("success"):
        raise HTTPException(
            status_code=500,
            detail="Refund risk prediction failed.",
        )

    return result


# -----------------------------
# 3. Ticket Triage
# -----------------------------

@app.post("/triage")
def triage_ticket(request: TriageRequest):

    try:
        category, confidence = classify_ticket(request.text)

        return {
            "success": True,
            "category": category,
            "confidence": round(float(confidence), 6),
            "input_text": request.text,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Ticket classification failed: {str(exc)}",
        )


# -----------------------------
# 4. Customer Support Agent
# -----------------------------

@app.post("/ask")
def ask_support_agent(request: AskRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    if request.session_id not in session_agents:
        session_agents[request.session_id] = SupportAgent()

    agent = session_agents[request.session_id]

    try:
        result = agent.process(request.message)

        return {
            "success": result.get("success", False),
            "session_id": request.session_id,
            "answer": result.get("answer"),
            "trace": result.get("trace", []),
            "memory": result.get("memory", {}),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Support agent failed: {str(exc)}",
        )
