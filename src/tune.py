
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE = 42


def load_training_data():
    """Load the saved training and testing datasets."""

    data = joblib.load(MODELS_DIR / "training_data.pkl")

    return (
        data["X_train"],
        data["X_test"],
        data["y_train"],
        data["y_test"],
    )


def tune_random_forest(X_train, y_train, cv):
    """Tune Random Forest using a three-by-three parameter grid."""

    model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        oob_score=True,
        n_jobs=-1,
    )

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 8, 16],
    }

    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )

    search.fit(X_train, y_train)

    print("\nRandom Forest best parameters:")
    print(search.best_params_)

    print("Random Forest best CV ROC-AUC:")
    print(round(search.best_score_, 4))

    return search


def tune_xgboost(X_train, y_train, cv):
    """Tune XGBoost with a reproducible randomized search."""

    model = XGBClassifier(
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=2,
    )

    param_distributions = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        return_train_score=True,
    )

    search.fit(X_train, y_train)

    print("\nXGBoost best parameters:")
    print(search.best_params_)

    print("XGBoost best CV ROC-AUC:")
    print(round(search.best_score_, 4))

    return search


def main():
    """Tune both tree-based models and select a CV champion."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_training_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("Starting Random Forest GridSearchCV...")
    rf_search = tune_random_forest(X_train, y_train, cv)

    print("\nStarting XGBoost RandomizedSearchCV...")
    xgb_search = tune_xgboost(X_train, y_train, cv)

    # Load the original Logistic Regression CV score.
    original_comparison = pd.read_csv(
        PROCESSED_DIR / "model_comparison.csv"
    )

    logistic_cv = original_comparison.loc[
        original_comparison["model"] == "Logistic Regression",
        "cv_roc_auc_mean",
    ].iloc[0]

    candidates = {
        "Logistic Regression": {
            "model": joblib.load(MODELS_DIR / "model_v1.pkl"),
            "cv_roc_auc": float(logistic_cv),
        },
        "Random Forest": {
            "model": rf_search.best_estimator_,
            "cv_roc_auc": float(rf_search.best_score_),
        },
        "XGBoost": {
            "model": xgb_search.best_estimator_,
            "cv_roc_auc": float(xgb_search.best_score_),
        },
    }

    champion_name = max(
        candidates,
        key=lambda name: candidates[name]["cv_roc_auc"],
    )

    champion = candidates[champion_name]

    joblib.dump(
        champion["model"],
        MODELS_DIR / "model_v2.pkl",
    )

    # Save tuned models separately for comparison.
    joblib.dump(
        rf_search.best_estimator_,
        MODELS_DIR / "random_forest_tuned.pkl",
    )

    joblib.dump(
        xgb_search.best_estimator_,
        MODELS_DIR / "xgboost_tuned.pkl",
    )

    summary = pd.DataFrame([
        {
            "model": name,
            "cv_roc_auc": details["cv_roc_auc"],
            "selected_as_champion": name == champion_name,
        }
        for name, details in candidates.items()
    ])

    summary.to_csv(
        PROCESSED_DIR / "tuned_model_comparison.csv",
        index=False,
    )

    print("\nTUNED MODEL COMPARISON")
    print(summary.to_string(index=False))

    print("\nChampion:", champion_name)
    print("Champion CV ROC-AUC:", round(champion["cv_roc_auc"], 4))
    print("Saved models/model_v2.pkl")


if __name__ == "__main__":
    main()
