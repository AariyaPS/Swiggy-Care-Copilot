# Additional Model Analysis

## 1. L1 vs L2 Regularisation

| penalty   |   zero_coefficients |   nonzero_coefficients |   accuracy |   precision |   recall |       f1 |   roc_auc |
|:----------|--------------------:|-----------------------:|-----------:|------------:|---------:|---------:|----------:|
| L1        |                   7 |                     31 |    0.91375 |         0.9 | 0.211765 | 0.342857 |  0.795113 |
| L2        |                   0 |                     38 |    0.91375 |         0.9 | 0.211765 | 0.342857 |  0.794093 |

L1 regularisation can shrink coefficients exactly to zero, performing embedded feature selection.

L2 regularisation penalises large coefficients but generally retains all features.

## 2. Random Forest Feature Importance

### Out-of-Bag Score

The OOB score is reported from the fitted tuned Random Forest, when available.

### Impurity Importance: Top 10

| feature              |   impurity_importance |
|:---------------------|----------------------:|
| delay_min            |             0.172014  |
| delay_ratio          |             0.16616   |
| actual_delivery_min  |             0.117898  |
| restaurant_rating    |             0.0514477 |
| value_per_item       |             0.0442528 |
| order_value_inr      |             0.0425808 |
| delivery_distance_km |             0.0422186 |
| avg_order_value_inr  |             0.0418378 |
| customer_tenure_days |             0.0371969 |
| promised_eta_min     |             0.0370956 |

### Permutation Importance: Top 10

| feature                 |   permutation_importance_mean |   permutation_importance_std |
|:------------------------|------------------------------:|-----------------------------:|
| delay_ratio             |                   0.0430226   |                  0.0176884   |
| delay_min               |                   0.0341769   |                  0.0154505   |
| restaurant_rating       |                   0.0205463   |                  0.00912689  |
| actual_delivery_min     |                   0.0154439   |                  0.00677363  |
| orders_last_90d         |                   0.00368737  |                  0.00184884  |
| order_value_inr         |                   0.00314109  |                  0.00459141  |
| city_tier_Metro         |                   0.00146277  |                  0.000901634 |
| weather_Clear           |                   0.00129     |                  0.00126295  |
| distance_band_Very Long |                   0.000878651 |                  0.00122395  |
| avg_order_value_inr     |                   0.000878651 |                  0.00675515  |

Permutation importance measures the decrease in test ROC-AUC when a feature is shuffled.

A feature with low or negative permutation importance may add little predictive value.

## 3. Metro vs Tier-2 Fairness Analysis

| city_tier   |   sample_size |   actual_refunds |   predicted_risky_count |   predicted_risky_share |   recall |   precision |
|:------------|--------------:|-----------------:|------------------------:|------------------------:|---------:|------------:|
| Metro       |           634 |               67 |                      71 |                0.111987 | 0.432836 |    0.408451 |
| Tier-2      |           166 |               18 |                      32 |                0.192771 | 0.555556 |    0.3125   |

- Absolute recall gap: 0.1227
- Absolute precision gap: 0.0960
- Absolute predicted-risk-share gap: 0.0808

Subgroup metrics should be interpreted alongside sample sizes and actual positive counts.

A small number of actual refund cases can make recall estimates unstable.

These comparisons are diagnostic and do not prove that the model is fair or free from discrimination.

## 4. Important Model Limitation

Delay-related features such as delay_min, delay_ratio and actual_delivery_min are only available after delivery.

Using them for a prediction made before delivery would introduce temporal data leakage.

A production model must define its prediction time and exclude features that would not be available at that time.