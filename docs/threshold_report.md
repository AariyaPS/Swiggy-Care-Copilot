# Refund Risk Threshold Analysis

## Business cost assumptions

- False positive cost: INR 15
- False negative cost: INR 120

Total cost = FP * 15 + FN * 120.

## Threshold comparison

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |       f1 |   total_cost_inr |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|-----------------:|
|         0.2 |  651 |   64 |   46 |   39 |    0.378641 | 0.458824 | 0.414894 |             6480 |
|         0.3 |  700 |   15 |   59 |   26 |    0.634146 | 0.305882 | 0.412698 |             7305 |
|         0.4 |  712 |    3 |   64 |   21 |    0.875    | 0.247059 | 0.385321 |             7725 |
|         0.5 |  714 |    1 |   68 |   17 |    0.944444 | 0.2      | 0.330097 |             8175 |

## Selected threshold

The selected threshold is 0.20.
The resulting total cost is INR 6480.

The threshold was selected by minimizing the specified business cost across the four evaluated thresholds.

The evaluation uses the test set as prescribed by the assignment. Because the test set is used for threshold selection, its cost should not be treated as an independent final performance estimate.