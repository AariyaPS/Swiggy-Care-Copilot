
"""Load versioned refund-risk models and generate predictions."""

from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

def load_model(version="v2"):
    """Load a saved model and its required preprocessing artifacts."""
    if version not in ("v1", "v2"):
        raise ValueError("version must be 'v1' or 'v2'")

    model = joblib.load(MODEL_DIR / f"model_{version}.pkl")
    threshold = joblib.load(MODEL_DIR / "risk_threshold.pkl")

    scaler = None
    if version == "v1":
        scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")

    training_data = joblib.load(MODEL_DIR / "training_data.pkl")
    feature_names = training_data["feature_names"]

    return {
        "model": model,
        "scaler": scaler,
        "threshold": threshold,
        "feature_names": feature_names,
        "version": version,
    }


def _prepare_features(order_dict, bundle):
    """Convert one order dictionary into the model's expected feature row."""
    row = pd.DataFrame([order_dict])

    # Reuse the same feature columns and order as training.
    row = row.reindex(columns=bundle["feature_names"], fill_value=0)
    return row


def predict_one(order_dict, version="v2"):
    """Return refund probability and risk classification for one order."""
    bundle = load_model(version)
    features = _prepare_features(order_dict, bundle)

    if bundle["scaler"] is not None:
        features = bundle["scaler"].transform(features)

    probability = float(bundle["model"].predict_proba(features)[0, 1])
    threshold = float(bundle["threshold"])

    return {
        "refund_probability": probability,
        "risk_threshold": threshold,
        "is_high_risk": probability >= threshold,
        "model_version": version,
    }


def predict_batch(input_csv, output_csv, version="v2"):
    """Predict refund risk for every row in an input CSV."""
    bundle = load_model(version)
    df = pd.read_csv(input_csv)

    features = df.reindex(
        columns=bundle["feature_names"],
        fill_value=0
    )

    if bundle["scaler"] is not None:
        features = bundle["scaler"].transform(features)

    probabilities = bundle["model"].predict_proba(features)[:, 1]
    threshold = float(bundle["threshold"])

    result = df.copy()
    result["refund_probability"] = probabilities
    result["risk_threshold"] = threshold
    result["is_high_risk"] = probabilities >= threshold
    result["model_version"] = version

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, float_format="%.17g")

    return result


if __name__ == "__main__":
    input_file = DATA_DIR / "orders_model.csv"
    output_file = DATA_DIR / "refund_predictions.csv"

    predictions = predict_batch(input_file, output_file)

    print(f"Predictions generated: {len(predictions)}")
    print(f"Saved to: {output_file}")
    print(predictions.head())
