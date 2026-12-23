
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"

FP_COST = 15
FN_COST = 120

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]


def main():
    """Evaluate champion model at different risk thresholds."""

    data = joblib.load(MODELS_DIR / "training_data.pkl")

    X_test = data["X_test"]
    y_test = data["y_test"]

    champion = joblib.load(MODELS_DIR / "model_v2.pkl")

    probabilities = champion.predict_proba(X_test)[:, 1]

    results = []

    print("Champion model: Tuned XGBoost")
    print("\nThreshold evaluation")
    print("-" * 65)

    for threshold in THRESHOLDS:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0,
        )

        total_cost = (
            fp * FP_COST
            + fn * FN_COST
        )

        results.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_cost_inr": total_cost,
        })

    results_df = pd.DataFrame(results)

    print(results_df.to_string(index=False))

    best_row = results_df.loc[
        results_df["total_cost_inr"].idxmin()
    ]

    best_threshold = float(best_row["threshold"])

    print("\nSelected risk threshold:", best_threshold)
    print("Minimum total cost: INR", int(best_row["total_cost_inr"]))

    # Save the selected operational threshold.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_threshold,
        MODELS_DIR / "risk_threshold.pkl",
    )

    results_df.to_csv(
        PROCESSED_DIR / "threshold_comparison.csv",
        index=False,
    )

    report = [
        "# Refund Risk Threshold Analysis",
        "",
        "## Business cost assumptions",
        "",
        f"- False positive cost: INR {FP_COST}",
        f"- False negative cost: INR {FN_COST}",
        "",
        "Total cost = FP * 15 + FN * 120.",
        "",
        "## Threshold comparison",
        "",
        results_df.to_markdown(index=False),
        "",
        "## Selected threshold",
        "",
        f"The selected threshold is {best_threshold:.2f}.",
        f"The resulting total cost is INR {int(best_row['total_cost_inr'])}.",
        "",
        "The threshold was selected by minimizing the specified business "
        "cost across the four evaluated thresholds.",
        "",
        "The evaluation uses the test set as prescribed by the assignment. "
        "Because the test set is used for threshold selection, its cost "
        "should not be treated as an independent final performance estimate.",
    ]

    (DOCS_DIR / "threshold_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nSaved risk_threshold.pkl and threshold report.")


if __name__ == "__main__":
    main()
