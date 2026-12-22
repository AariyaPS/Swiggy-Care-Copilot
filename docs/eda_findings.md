# Exploratory Data Analysis

## 1. Five-Number Summary

     order_value_inr  delivery_distance_km  actual_delivery_min  restaurant_rating
min             95.0                   0.4                 13.0                2.5
25%            245.0                   2.4                 39.0                3.8
50%            311.0                   3.7                 49.0                4.1
75%            429.0                   5.4                 59.0                4.4
max           8874.0                  14.0                290.0                5.0

## 2. Skewness Analysis

order_value_inr         12.593882
actual_delivery_min      2.599167
delivery_distance_km     1.064878
restaurant_rating       -0.143823

The most skewed column among the four analysed variables is
`order_value_inr`, with skewness 12.5939.

A positive skew indicates a longer right tail, while a negative
skew indicates a longer left tail. The distribution should be
interpreted alongside its descriptive statistics.

## 3. IQR Outlier Counts

- order_value_inr: 410 outliers
- delivery_distance_km: 105 outliers
- actual_delivery_min: 105 outliers
- restaurant_rating: 23 outliers

## 4. Correlation with Refund Requests

actual_delivery_min     0.332252
restaurant_rating      -0.119980
order_hour              0.078369
items_count             0.050330
avg_order_value_inr     0.036616
orders_last_90d        -0.036409
customer_tenure_days   -0.017518
delivery_distance_km    0.016058
promised_eta_min        0.014324
customer_age           -0.007210
order_value_inr         0.003169

## 5. Refund Rates by Group

### city_tier

           refund_rate  orders
city_tier                     
Metro           0.1005    3183
Tier-2          0.1310     817

### payment_mode

                  refund_rate  orders
payment_mode                         
Card                   0.1077     743
Cash on Delivery       0.1210     694
UPI                    0.1006    2157
Wallet                 0.1133     406

### weather

         refund_rate  orders
weather                     
Clear         0.0972    3230
Rain          0.1468     770

## 6. Business Interpretation

- Correlation indicates association, not causation.
- Refund rates across city tiers may reveal geographical differences.
- Payment-mode refund rates may help identify payment-related patterns.
- Weather-related refund rates may reveal delivery disruption patterns.
- Outliers are retained because extreme values may be legitimate orders.
