
# Model Registry

## Project
Swiggy Care Copilot - Refund Risk Prediction

## Dataset
- Source: Synthetic Swiggy order dataset
- Original orders: 4,080
- Cleaned orders: 4,000
- Training samples: 3,200
- Testing samples: 800
- Target: refund_requested
- Split: Stratified 80/20
- Random state: 42

## Model Versions

| Version | Model | Purpose | Artifact |
|---|---|---|---|
| v1 | Logistic Regression | Baseline refund-risk classifier | model_v1.pkl |
| v2 | Tuned XGBoost | Champion refund-risk classifier | model_v2.pkl |

## Model v1: Logistic Regression

- Algorithm: Logistic Regression
- Preprocessing: StandardScaler
- Maximum iterations: 2,000
- Test accuracy: 0.9137
- Test ROC-AUC: 0.7938
- Artifact: model_v1.pkl
- Scaler: feature_scaler.pkl

## Model v2: Tuned XGBoost

- Algorithm: XGBoost Classifier
- Best parameters:
  - n_estimators: 200
  - max_depth: 2
  - learning_rate: 0.03
  - subsample: 1.0
  - colsample_bytree: 0.7
- Five-fold CV ROC-AUC: 0.7759
- Selected as champion based on training cross-validation ROC-AUC.
- Artifact: model_v2.pkl
- Test accuracy: 0.9150
- Test precision: 0.8696
- Test recall: 0.2353
- Test F1-score: 0.3704
- Test ROC-AUC: 0.7502

## Threshold Configuration

- Selected threshold: 0.20
- Selection criterion: Minimum business cost
- False-positive cost: INR 15
- False-negative cost: INR 120
- Minimum test business cost: INR 6,480
- Artifact: risk_threshold.pkl

## Customer Segmentation

- Algorithm: KMeans
- Selected clusters: 3
- Random state: 42
- Scaler and clustering model: segmenter.pkl

## Additional Artifacts

| Artifact | Description |
|---|---|
| random_forest_base.pkl | Initial Random Forest |
| random_forest_tuned.pkl | Tuned Random Forest |
| xgboost_base.pkl | Initial XGBoost |
| xgboost_tuned.pkl | Tuned XGBoost |
| training_data.pkl | Reproducible train/test split |
| feature_scaler.pkl | Logistic Regression scaler |

## Reproducibility

- Random state: 42
- Data split: Stratified
- Cross-validation: 5-fold StratifiedKFold
- Model tuning: GridSearchCV and RandomizedSearchCV
- Champion selection: Highest mean cross-validation ROC-AUC

## Important Limitations

- The dataset is synthetic and does not establish real-world performance.
- The refund class is imbalanced.
- Delay-related features are available only after delivery. Using them for pre-delivery predictions introduces temporal leakage.
- Tier-2 fairness metrics are based on a relatively small number of actual refund cases.
- Model performance and subgroup metrics should be monitored before production use.
