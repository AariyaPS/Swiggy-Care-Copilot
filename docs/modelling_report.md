# Refund Prediction Modelling Report

## Dataset split

- Total orders: 4000
- Training rows: 3200
- Testing rows: 800
- Features: 38
- Split: 80/20 stratified
- Random state: 42

## Model comparison

| model               |   accuracy |   precision |   recall |       f1 |   roc_auc |   train_accuracy |   cv_roc_auc_mean |   cv_roc_auc_std |   train_cv_gap |
|:--------------------|-----------:|------------:|---------:|---------:|----------:|-----------------:|------------------:|-----------------:|---------------:|
| Logistic Regression |    0.91375 |    0.9      | 0.211765 | 0.342857 |  0.793797 |         0.905312 |          0.764988 |        0.0317802 |       0.140325 |
| Random Forest       |    0.91625 |    0.95     | 0.223529 | 0.361905 |  0.734241 |         1        |          0.736771 |        0.0194549 |       0.263229 |
| XGBoost             |    0.915   |    0.869565 | 0.235294 | 0.37037  |  0.75016  |         0.930625 |          0.746352 |        0.0208255 |       0.184273 |

## Interpretation

The baseline accuracy is high because refund cases are a minority.
Accuracy alone is therefore insufficient.
Precision measures how many predicted refunds were correct.
Recall measures how many actual refunds were identified.
F1-score balances precision and recall.
ROC-AUC measures ranking ability across classification thresholds.

The cross-validation results are calculated on training data only.



## Prediction Consistency Validation

- Batch predictions generated for all 4,000 orders.
- 20 orders sampled using random seed 42.
- Each sampled order was predicted using both predict_one() and predict_batch().
- Maximum absolute probability difference: 9.02e-17.
- Required tolerance: 1e-9.
- Result: All 20 predictions passed.
- CSV floating-point precision preserved using 17 significant digits.
