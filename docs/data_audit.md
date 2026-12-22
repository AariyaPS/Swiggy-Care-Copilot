# Data Audit Report

## 1. Dataset Overview

- Number of rows: 4080
- Number of columns: 21
- Exact duplicate rows: 80

## 2. Data Types

```text
order_id                 object
customer_id              object
order_date               object
order_hour                int64
city                     object
city_tier                object
cuisine_category         object
membership_level         object
payment_mode             object
weather                  object
items_count               int64
order_value_inr           int64
delivery_distance_km    float64
promised_eta_min          int64
actual_delivery_min       int64
restaurant_rating       float64
customer_age            float64
customer_tenure_days      int64
orders_last_90d           int64
avg_order_value_inr       int64
refund_requested          int64
```

## 3. Missing Values

```text
order_id                  0
customer_id               0
order_date                0
order_hour                0
city                      0
city_tier                 0
cuisine_category          0
membership_level          0
payment_mode              0
weather                   0
items_count               0
order_value_inr           0
delivery_distance_km      0
promised_eta_min          0
actual_delivery_min       0
restaurant_rating       169
customer_age            195
customer_tenure_days      0
orders_last_90d           0
avg_order_value_inr       0
refund_requested          0
```

## 4. Numerical Summary

```text
        order_hour  items_count  order_value_inr  delivery_distance_km  promised_eta_min  actual_delivery_min  restaurant_rating  customer_age  customer_tenure_days  orders_last_90d  avg_order_value_inr  refund_requested
count  4080.000000  4080.000000      4080.000000           4080.000000       4080.000000          4080.000000        3911.000000   3885.000000           4080.000000      4080.000000          4080.000000       4080.000000
mean     17.283333     3.589216       397.343873              4.132034         36.512255            50.958333           4.084045     40.797683            557.573529        10.912990           370.720343          0.106863
std       3.780392     1.583620       370.399715              2.368741          9.917178            18.839660           0.491884     13.888690            293.421539         5.775062           184.174252          0.308977
min      10.000000     1.000000        95.000000              0.400000         15.000000            13.000000           2.500000     18.000000              3.000000         1.000000           156.000000          0.000000
25%      14.000000     2.000000       244.750000              2.400000         29.000000            39.000000           3.700000     28.000000            417.750000         5.000000           262.000000          0.000000
50%      18.000000     3.000000       312.000000              3.700000         35.000000            49.000000           4.100000     41.000000            588.000000        13.000000           298.500000          0.000000
75%      20.000000     5.000000       430.000000              5.400000         42.000000            59.000000           4.400000     53.000000            755.000000        15.000000           355.000000          0.000000
max      23.000000     9.000000      8874.000000             14.000000         80.000000           290.000000           5.000000     65.000000           1309.000000        22.000000           963.000000          1.000000
```

## 5. Initial Observations

- order_date is stored as an object and requires datetime conversion.
- restaurant_rating contains missing values.
- customer_age contains missing values.
- order_value_inr has a maximum substantially higher than its median.
- actual_delivery_min also has a wide range.
- refund_requested is a binary target variable.

## 6. Data Quality Plan

- Remove exact duplicate records during cleaning.
- Convert order_date into datetime format.
- Impute missing numerical values using the median.
- Flag high-value orders using the IQR method.
- Preserve flagged outliers rather than deleting them.
