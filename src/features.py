
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def build_features(df):
    """
    Engineer features from cleaned order data.

    Includes date, delivery, value, distance and membership features,
    along with one-hot encoded categorical variables.
    """

    features = df.copy()

    # Date-based features
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek
    features["is_weekend"] = (
        features["order_dayofweek"] >= 5
    ).astype(int)

    # Delivery delay features
    features["delay_min"] = (
        features["actual_delivery_min"] -
        features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"] /
        features["promised_eta_min"]
    )

    # Order value per item
    features["value_per_item"] = (
        features["order_value_inr"] /
        features["items_count"]
    )

    # Distance bands covering the full observed range
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=[-float("inf"), 2, 5, 8, float("inf")],
        labels=["Short", "Medium", "Long", "Very Long"],
        include_lowest=True,
    )

    # Ordinal membership encoding
    membership_order = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2,
    }

    features["membership_level_encoded"] = (
        features["membership_level"].map(membership_order)
    )

    if features["membership_level_encoded"].isnull().any():
        raise ValueError("Unexpected membership level found.")

    # One-hot encode categorical columns
    categorical_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather",
        "distance_band",
    ]

    features = pd.get_dummies(
        features,
        columns=categorical_columns,
        dtype=int,
    )

    # Convert date to string for CSV storage
    features["order_date"] = features["order_date"].dt.strftime(
        "%d-%m-%Y"
    )

    # Save engineered features
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DATA_DIR / "orders_features.csv"
    features.to_csv(output_path, index=False)

    print(f"Feature dataset saved to: {output_path}")
    print(f"Feature dataset shape: {features.shape}")
    print(
        "Missing values:",
        int(features.isnull().sum().sum()),
    )

    return features


if __name__ == "__main__":
    input_path = PROCESSED_DATA_DIR / "orders_clean.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            "Cleaned orders not found. Run 'python -m src.data' first."
        )

    cleaned_orders = pd.read_csv(
        input_path,
        parse_dates=["order_date"],
    )

    build_features(cleaned_orders)

    print("\nFeature engineering completed successfully.")