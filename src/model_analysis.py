
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODELS = ROOT / "models"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"


# --------------------------------------------------
# 1. L1 AND L2 REGULARISATION ANALYSIS
# --------------------------------------------------

def regularisation_analysis(data):
    """
    Compare L1 and L2 Logistic Regression.

    L1 can reduce coefficients to exactly zero.
    L2 penalises large coefficients but generally
    retains all features.
    """

    X_train = data["X_train_scaled"]
    X_test = data["X_test_scaled"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    features = data["feature_names"]

    results = []

    for penalty in ["l1", "l2"]:

        model = LogisticRegression(
            penalty=penalty,
            solver="liblinear",
            C=1.0,
            max_iter=2000,
            random_state=42,
        )

        model.fit(X_train, y_train)

        coefficients = model.coef_[0]

        zero_count = int(
            np.sum(np.isclose(coefficients, 0))
        )

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        results.append({
            "penalty": penalty.upper(),
            "zero_coefficients": zero_count,
            "nonzero_coefficients": (
                len(coefficients) - zero_count
            ),
            "accuracy": accuracy_score(
                y_test, predictions
            ),
            "precision": precision_score(
                y_test, predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_test, predictions,
                zero_division=0,
            ),
            "f1": f1_score(
                y_test, predictions,
                zero_division=0,
            ),
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
        })

        coefficient_table = pd.DataFrame({
            "feature": features,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }).sort_values(
            "absolute_coefficient",
            ascending=False,
        )

        coefficient_table.to_csv(
            PROCESSED / f"logistic_{penalty}_coefficients.csv",
            index=False,
        )

    return pd.DataFrame(results)


# --------------------------------------------------
# 2. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

def random_forest_analysis(data):
    """
    Evaluate tuned Random Forest using:
    - Out-of-bag score
    - Impurity-based feature importance
    - Permutation importance using test ROC-AUC
    """

    model = joblib.load(
        MODELS / "random_forest_tuned.pkl"
    )

    X_test = data["X_test"]
    y_test = data["y_test"]

    # Impurity-based feature importance.
    importance = pd.DataFrame({
        "feature": data["feature_names"],
        "impurity_importance": model.feature_importances_,
    }).sort_values(
        "impurity_importance",
        ascending=False,
    )

    # Permutation importance.
    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=1,
    )

    permutation_table = pd.DataFrame({
        "feature": data["feature_names"],
        "permutation_importance_mean": (
            permutation.importances_mean
        ),
        "permutation_importance_std": (
            permutation.importances_std
        ),
    }).sort_values(
        "permutation_importance_mean",
        ascending=False,
    )

    importance.to_csv(
        PROCESSED / "rf_impurity_importance.csv",
        index=False,
    )

    permutation_table.to_csv(
        PROCESSED / "rf_permutation_importance.csv",
        index=False,
    )

    # Print OOB score if available.
    print("\nRandom Forest OOB score:")

    if hasattr(model, "oob_score_"):
        print(round(model.oob_score_, 4))
    else:
        print(
            "OOB score unavailable for this fitted model."
        )

    print("\nTop 10 impurity importances:")

    print(
        importance.head(10).to_string(index=False)
    )

    print("\nTop 10 permutation importances:")

    print(
        permutation_table.head(10).to_string(index=False)
    )

    return importance, permutation_table


# --------------------------------------------------
# 3. METRO VS TIER-2 FAIRNESS ANALYSIS
# --------------------------------------------------

def fairness_analysis(data):
    """
    Compare refund prediction performance across Metro
    and Tier-2 customers using the one-hot encoded
    city_tier columns in X_test.
    """

    X_test = data["X_test"]
    y_test = data["y_test"]

    # Load the selected champion model.
    model = joblib.load(
        MODELS / "model_v2.pkl"
    )

    # Load the selected business threshold.
    threshold = joblib.load(
        MODELS / "risk_threshold.pkl"
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    actual = np.asarray(y_test)

    # Identify groups using one-hot encoded columns.
    metro_mask = (
        X_test["city_tier_Metro"].values == 1
    )

    tier2_mask = (
        X_test["city_tier_Tier-2"].values == 1
    )

    groups = {
        "Metro": metro_mask,
        "Tier-2": tier2_mask,
    }

    rows = []

    for tier, mask in groups.items():

        group_actual = actual[mask]
        group_predictions = predictions[mask]

        sample_size = int(mask.sum())

        actual_refunds = int(
            group_actual.sum()
        )

        true_positives = int(
            (
                (group_actual == 1)
                & (group_predictions == 1)
            ).sum()
        )

        predicted_risky = int(
            group_predictions.sum()
        )

        recall = (
            true_positives / actual_refunds
            if actual_refunds > 0
            else 0
        )

        precision = (
            true_positives / predicted_risky
            if predicted_risky > 0
            else 0
        )

        rows.append({
            "city_tier": tier,
            "sample_size": sample_size,
            "actual_refunds": actual_refunds,
            "predicted_risky_count": predicted_risky,
            "predicted_risky_share": (
                predicted_risky / sample_size
                if sample_size > 0 else 0
            ),
            "recall": recall,
            "precision": precision,
        })

    report = pd.DataFrame(rows)

    report.to_csv(
        PROCESSED / "fairness_comparison.csv",
        index=False,
    )

    print("\nMetro vs Tier-2 fairness comparison:")

    print(
        report.to_string(index=False)
    )

    return report


# --------------------------------------------------
# 4. GENERATE COMPLETE ANALYSIS REPORT
# --------------------------------------------------

def run_analysis():
    """
    Run all additional model analyses and save
    results as CSV files and a Markdown report.
    """

    MODELS.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True,
    )

    DOCS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load saved train-test split.
    data = joblib.load(
        MODELS / "training_data.pkl"
    )

    print("\n" + "=" * 60)
    print("L1 VS L2 REGULARISATION ANALYSIS")
    print("=" * 60)

    regularisation = regularisation_analysis(data)

    print(
        regularisation.to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("RANDOM FOREST FEATURE ANALYSIS")
    print("=" * 60)

    importance, permutation = (
        random_forest_analysis(data)
    )

    print("\n" + "=" * 60)
    print("METRO VS TIER-2 FAIRNESS ANALYSIS")
    print("=" * 60)

    fairness = fairness_analysis(data)

    # Calculate subgroup metric gaps.
    recall_gap = abs(
        fairness.loc[0, "recall"]
        - fairness.loc[1, "recall"]
    )

    precision_gap = abs(
        fairness.loc[0, "precision"]
        - fairness.loc[1, "precision"]
    )

    risky_share_gap = abs(
        fairness.loc[0, "predicted_risky_share"]
        - fairness.loc[1, "predicted_risky_share"]
    )

    # Generate Markdown report.
    report = [
        "# Additional Model Analysis",
        "",
        "## 1. L1 vs L2 Regularisation",
        "",
        regularisation.to_markdown(index=False),
        "",
        "L1 regularisation can shrink coefficients exactly "
        "to zero, performing embedded feature selection.",
        "",
        "L2 regularisation penalises large coefficients "
        "but generally retains all features.",
        "",
        "## 2. Random Forest Feature Importance",
        "",
        "### Out-of-Bag Score",
        "",
        "The OOB score is reported from the fitted tuned "
        "Random Forest, when available.",
        "",
        "### Impurity Importance: Top 10",
        "",
        importance.head(10).to_markdown(index=False),
        "",
        "### Permutation Importance: Top 10",
        "",
        permutation.head(10).to_markdown(index=False),
        "",
        "Permutation importance measures the decrease in "
        "test ROC-AUC when a feature is shuffled.",
        "",
        "A feature with low or negative permutation "
        "importance may add little predictive value.",
        "",
        "## 3. Metro vs Tier-2 Fairness Analysis",
        "",
        fairness.to_markdown(index=False),
        "",
        f"- Absolute recall gap: {recall_gap:.4f}",
        f"- Absolute precision gap: {precision_gap:.4f}",
        f"- Absolute predicted-risk-share gap: {risky_share_gap:.4f}",
        "",
        "Subgroup metrics should be interpreted alongside "
        "sample sizes and actual positive counts.",
        "",
        "A small number of actual refund cases can make "
        "recall estimates unstable.",
        "",
        "These comparisons are diagnostic and do not prove "
        "that the model is fair or free from discrimination.",
        "",
        "## 4. Important Model Limitation",
        "",
        "Delay-related features such as delay_min, "
        "delay_ratio and actual_delivery_min are only "
        "available after delivery.",
        "",
        "Using them for a prediction made before delivery "
        "would introduce temporal data leakage.",
        "",
        "A production model must define its prediction time "
        "and exclude features that would not be available "
        "at that time.",
    ]

    report_path = (
        DOCS / "model_analysis_report.md"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nGenerated files:")
    print("- docs/model_analysis_report.md")
    print("- data/processed/fairness_comparison.csv")
    print("- data/processed/rf_impurity_importance.csv")
    print("- data/processed/rf_permutation_importance.csv")
    print("- data/processed/logistic_l1_coefficients.csv")
    print("- data/processed/logistic_l2_coefficients.csv")


if __name__ == "__main__":
    run_analysis()
