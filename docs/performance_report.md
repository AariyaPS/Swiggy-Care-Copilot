# Prediction Performance Report

## Benchmark results

- Dataset rows: 4000
- Individual predictions measured: 100
- Individual average latency: 42.341536 ms/order
- Batch prediction total time: 0.122698 seconds
- Batch average latency: 0.030675 ms/order
- Maximum probability difference: 0
- Consistency tolerance: 1e-9
- Consistency check: PASS

## Methodology

- Model version: v2
- Individual prediction: first 100 engineered records.
- Batch prediction: complete engineered dataset.
- Predictions compared: first 100 records.
- Timing includes model loading and file I/O where applicable.
