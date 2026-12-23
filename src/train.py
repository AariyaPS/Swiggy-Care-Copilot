
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

TARGET = "refund_requested"

EXCLUDED_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    TARGET,
]


def load_modeling_data():
    """Load orders and prepare numerical model features."""

    df = pd.read_csv(PROCESSED_DIR / "orders_model.csv")

    X = df.drop(columns=EXCLUDED_COLUMNS, errors="ignore")
    y = df[TARGET].astype(int)

    X = X.astype(float)

    return df, X, y


def create_train_test_split(X, y):
    """Create a stratified 80/20 train-test split."""

    from sklearn.model_selection import train_test_split

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Evaluate a fitted classifier on training and testing data."""

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "train_accuracy": accuracy_score(
            y_train, model.predict(X_train)
        ),
    }

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    for key, value in metrics.items():
        if key != "model":
            print(f"{key}: {value:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    return model, metrics


def run_training():
    """Train and compare the three refund prediction classifiers."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    df, X, y = load_modeling_data()

    X_train, X_test, y_train, y_test = create_train_test_split(X, y)

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Features:", X.shape[1])

    # Logistic Regression requires scaled features.
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, MODELS_DIR / "feature_scaler.pkl")

    # Classifiers.
    models = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
            X_train_scaled,
            X_test_scaled,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                oob_score=True,
                n_jobs=-1,
            ),
            X_train,
            X_test,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
                n_jobs=2,
            ),
            X_train,
            X_test,
        ),
    }

    results = []
    fitted_models = {}

    for name, (model, train_data, test_data) in models.items():

        fitted_model, metrics = evaluate_model(
            name,
            model,
            train_data,
            test_data,
            y_train,
            y_test,
        )

        fitted_models[name] = fitted_model
        results.append(metrics)

        if name == "Random Forest":
            print(
                "\nRandom Forest OOB score:",
                round(fitted_model.oob_score_, 4),
            )

    # Five-fold stratified cross-validation on training data only.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    cv_results = []

    print("\n\nFIVE-FOLD CROSS-VALIDATION")

    for name, (model, train_data, _) in models.items():

        scores = cross_val_score(
            model,
            train_data,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        )

        mean_score = scores.mean()
        std_score = scores.std()

        print(
            f"{name}: "
            f"ROC-AUC = {mean_score:.4f} "
            f"+/- {std_score:.4f}"
        )

        cv_results.append({
            "model": name,
            "cv_roc_auc_mean": mean_score,
            "cv_roc_auc_std": std_score,
        })

    comparison = pd.DataFrame(results)
    cv_comparison = pd.DataFrame(cv_results)

    comparison = comparison.merge(
        cv_comparison,
        on="model",
    )

    # comparison["train_cv_gap"] = (
    #     comparison["train_accuracy"]
    #     - comparison["cv_roc_auc_mean"]
    # )

    comparison.to_csv(
        PROCESSED_DIR / "model_comparison.csv",
        index=False,
    )

    print("\n\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    # Save the fitted baseline model.
    baseline = fitted_models["Logistic Regression"]

    joblib.dump(
        baseline,
        MODELS_DIR / "model_v1.pkl",
    )

    # Save the other fitted models for later tuning and analysis.
    joblib.dump(
        fitted_models["Random Forest"],
        MODELS_DIR / "random_forest_base.pkl",
    )

    joblib.dump(
        fitted_models["XGBoost"],
        MODELS_DIR / "xgboost_base.pkl",
    )

    # Save feature names and test/train split for later analysis.
    joblib.dump(
        {
            "X_train": X_train,
            "X_test": X_test,
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": list(X.columns),
        },
        MODELS_DIR / "training_data.pkl",
    )

    # Write initial modelling report.
    report = [
        "# Refund Prediction Modelling Report",
        "",
        "## Dataset split",
        "",
        f"- Total orders: {len(df)}",
        f"- Training rows: {len(X_train)}",
        f"- Testing rows: {len(X_test)}",
        f"- Features: {X.shape[1]}",
        "- Split: 80/20 stratified",
        "- Random state: 42",
        "",
        "## Model comparison",
        "",
        comparison.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "The baseline accuracy is high because refund cases are a minority.",
        "Accuracy alone is therefore insufficient.",
        "Precision measures how many predicted refunds were correct.",
        "Recall measures how many actual refunds were identified.",
        "F1-score balances precision and recall.",
        "ROC-AUC measures ranking ability across classification thresholds.",
        "",
        "The cross-validation results are calculated on training data only.",
    ]

    (DOCS_DIR / "modelling_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nSaved model_v1.pkl and comparison report.")


if __name__ == "__main__":
    run_training()
