# Customer Segmentation Report

## K-Means evaluation

|   k |   inertia |   silhouette_score |
|----:|----------:|-------------------:|
|   2 |  1473.63  |           0.533694 |
|   3 |   465.906 |           0.700049 |
|   4 |   362.448 |           0.58247  |
|   5 |   305.233 |           0.577652 |
|   6 |   260.35  |           0.491857 |

## Selected number of clusters

The selected number of clusters is K=3, based on the highest silhouette score.

Inertia measures within-cluster squared distances. Lower inertia indicates tighter clusters, but it normally decreases as K increases.

The silhouette score measures how well-separated clusters are. A higher score indicates better-defined clusters.

## Customer segment profiles

|   segment |   customer_count |   avg_orders_last_90d |   avg_order_value_inr |   avg_tenure_days |   avg_total_orders |   refund_rate |
|----------:|-----------------:|----------------------:|----------------------:|------------------:|-------------------:|--------------:|
|         0 |              366 |               2.22131 |               325.948 |           60.9863 |            1.84426 |      0.115782 |
|         1 |              412 |              14.0049  |               278.585 |          704.573  |            6.32282 |      0.100964 |
|         2 |              270 |               5.12222 |               740.004 |          510.993  |            2.66667 |      0.126764 |

## Interpretation

Segments are based on order frequency, average order value, and customer tenure. Compare the profile averages to identify high-frequency, high-value, newer, and established customers.

Refund rate is calculated from the customers' observed orders and is used for profiling, not for clustering.