
"""Deterministic customer-support tools for the Swiggy Care Copilot."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.predict import predict_one
from src import rag


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLEAN_ORDERS_PATH = PROCESSED_DIR / "orders_clean.csv"
MODEL_ORDERS_PATH = PROCESSED_DIR / "orders_model.csv"

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")


def _validate_order_id(order_id):
    """Validate the expected order ID format."""
    if not isinstance(order_id, str):
        return False

    return bool(ORDER_ID_PATTERN.fullmatch(order_id.strip().upper()))


def get_order_details(order_id):
    """Retrieve basic order details using an order ID."""
    if not _validate_order_id(order_id):
        return {
            "success": False,
            "error": "Invalid order ID. Expected format: ORD followed by 6 digits."
        }

    order_id = order_id.strip().upper()

    if not CLEAN_ORDERS_PATH.exists():
        return {
            "success": False,
            "error": "Cleaned order dataset was not found."
        }

    orders = pd.read_csv(CLEAN_ORDERS_PATH)
    match = orders.loc[orders["order_id"] == order_id]

    if match.empty:
        return {
            "success": False,
            "error": f"No order found with ID {order_id}."
        }

    order = match.iloc[0]

    promised = int(order["promised_eta_min"])
    actual = int(order["actual_delivery_min"])
    delay = max(actual - promised, 0)

    return {
        "success": True,
        "order_id": order_id,
        "customer_id": str(order["customer_id"]),
        "city": str(order["city"]),
        "membership_level": str(order["membership_level"]),
        "payment_mode": str(order["payment_mode"]),
        "order_value_inr": float(order["order_value_inr"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": delay,
        "restaurant_rating": float(order["restaurant_rating"])
    }


def check_delay_compensation(order_id):
    """Calculate late-delivery compensation according to policy P01."""
    details = get_order_details(order_id)

    if not details["success"]:
        return details

    delay = details["delay_min"]

    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0

    return {
        "success": True,
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": compensation,
        "policy_id": "P01",
        "message": (
            f"Eligible for INR {compensation} wallet credit."
            if compensation
            else "No late-delivery compensation applies."
        )
    }


def predict_refund_risk(order_id):
    """Predict refund risk using the trained v2 model."""
    if not _validate_order_id(order_id):
        return {
            "success": False,
            "error": "Invalid order ID. Expected format: ORD followed by 6 digits."
        }

    order_id = order_id.strip().upper()

    if not MODEL_ORDERS_PATH.exists():
        return {
            "success": False,
            "error": "Engineered model dataset was not found."
        }

    orders = pd.read_csv(MODEL_ORDERS_PATH)
    match = orders.loc[orders["order_id"] == order_id]

    if match.empty:
        return {
            "success": False,
            "error": f"No model record found for order {order_id}."
        }

    # Remove identifiers, date and target before prediction.
    # predict_one() selects the exact training feature columns.
    order_features = match.iloc[0].drop(
        labels=[
            "order_id",
            "customer_id",
            "order_date",
            "refund_requested"
        ],
        errors="ignore"
    ).to_dict()

    prediction = predict_one(order_features, version="v2")

    return {
        "success": True,
        "order_id": order_id,
        **prediction
    }


@lru_cache(maxsize=1)
def _load_policy_resources():
    """Load policy chunks, embeddings and MiniLM once for reuse."""
    chunks = rag.section_chunker(rag.load_policy_text())

    embedding_path = (
        PROCESSED_DIR / "policy_section_embeddings.npy"
    )

    if not embedding_path.exists():
        raise FileNotFoundError(
            "Policy embeddings not found. Run python -m src.rag first."
        )

    embeddings = np.load(embedding_path)

    model = SentenceTransformer(rag.EMBEDDING_MODEL_NAME)

    return chunks, embeddings, model


def search_policy(query, top_k=3):
    """Retrieve the most relevant policy sections for a question."""
    if not isinstance(query, str) or not query.strip():
        return {
            "success": False,
            "error": "Policy search query cannot be empty."
        }

    try:
        chunks, embeddings, model = _load_policy_resources()

        results = rag.retrieve_semantic(
            query=query.strip(),
            chunks=chunks,
            embeddings=embeddings,
            model=model,
            top_k=top_k
        )

        return {
            "success": True,
            "query": query,
            "results": [
                {
                    "policy_id": result["policy_id"],
                    "title": result["title"],
                    "text": result["text"],
                    "similarity_score": round(result["score"], 4)
                }
                for result in results
            ]
        }

    except Exception as exc:
        return {
            "success": False,
            "error": f"Policy search failed: {str(exc)}"
        }
