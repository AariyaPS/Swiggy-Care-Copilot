
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]


def create_customer_dataset(orders):
    """Create one customer-level row with segmentation features and refund rate."""

    customer_features = (
        orders.groupby("customer_id")[SEGMENT_FEATURES]
        .first()
        .reset_index()
    )

    customer_refunds = (
        orders.groupby("customer_id")
        .agg(
            total_orders=("order_id", "count"),
            refund_rate=("refund_requested", "mean"),
        )
        .reset_index()
    )

    customers = customer_features.merge(
        customer_refunds,
        on="customer_id",
        how="left",
    )

    return customers


def evaluate_kmeans(customers):
    """Evaluate K-Means for K=2 through K=6."""

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(
        customers[SEGMENT_FEATURES]
    )

    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(scaled_features)

        inertia = model.inertia_
        silhouette = silhouette_score(
            scaled_features,
            labels,
        )

        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette,
        })

    metrics = pd.DataFrame(results)
    return scaler, scaled_features, metrics


def fit_final_segmenter(customers, scaler, scaled_features, metrics):
    """Fit the final K-Means model using the best silhouette score."""

    best_k = int(
        metrics.loc[
            metrics["silhouette_score"].idxmax(),
            "k",
        ]
    )

    model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10,
    )

    customers = customers.copy()
    customers["segment"] = model.fit_predict(scaled_features)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Save the scaler and fitted K-Means model together.
    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
            "features": SEGMENT_FEATURES,
            "best_k": best_k,
        },
        MODELS_DIR / "segmenter.pkl",
    )

    return customers, best_k


def create_segment_profiles(customers):
    """Generate customer counts, feature averages and refund rates."""

    profiles = (
        customers.groupby("segment")
        .agg(
            customer_count=("customer_id", "nunique"),
            avg_orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            avg_tenure_days=("customer_tenure_days", "mean"),
            avg_total_orders=("total_orders", "mean"),
            refund_rate=("refund_rate", "mean"),
        )
        .reset_index()
    )

    return profiles


def write_segmentation_report(metrics, profiles, best_k):
    """Write actual clustering evaluation and customer profile results."""

    lines = [
        "# Customer Segmentation Report",
        "",
        "## K-Means evaluation",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Selected number of clusters",
        "",
        f"The selected number of clusters is K={best_k}, "
        "based on the highest silhouette score.",
        "",
        "Inertia measures within-cluster squared distances. "
        "Lower inertia indicates tighter clusters, but it normally "
        "decreases as K increases.",
        "",
        "The silhouette score measures how well-separated clusters are. "
        "A higher score indicates better-defined clusters.",
        "",
        "## Customer segment profiles",
        "",
        profiles.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Segments are based on order frequency, average order value, "
        "and customer tenure. Compare the profile averages to identify "
        "high-frequency, high-value, newer, and established customers.",
        "",
        "Refund rate is calculated from the customers' observed orders "
        "and is used for profiling, not for clustering.",
    ]

    report_path = DOCS_DIR / "segmentation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_segmentation():
    """Run the complete customer segmentation workflow."""

    orders = pd.read_csv(
        PROCESSED_DIR / "orders_features.csv"
    )

    customers = create_customer_dataset(orders)

    scaler, scaled_features, metrics = evaluate_kmeans(customers)

    customers, best_k = fit_final_segmenter(
        customers,
        scaler,
        scaled_features,
        metrics,
    )

    profiles = create_segment_profiles(customers)

    # Save customer-level segments.
    customers.to_csv(
        PROCESSED_DIR / "customer_segments.csv",
        index=False,
    )

    # Attach each customer's segment to every order.
    orders_model = orders.merge(
        customers[["customer_id", "segment"]],
        on="customer_id",
        how="left",
    )

    orders_model.to_csv(
        PROCESSED_DIR / "orders_model.csv",
        index=False,
    )

    metrics.to_csv(
        PROCESSED_DIR / "kmeans_metrics.csv",
        index=False,
    )

    write_segmentation_report(metrics, profiles, best_k)

    print("\nCustomer count:", len(customers))
    print("\nK-Means evaluation:")
    print(metrics.to_string(index=False))

    print("\nSelected K:", best_k)
    print("\nSegment profiles:")
    print(profiles.to_string(index=False))

    print("\nOrders with segments:", len(orders_model))
    print("\nSaved segmenter.pkl and segmentation output files.")


if __name__ == "__main__":
    run_segmentation()
