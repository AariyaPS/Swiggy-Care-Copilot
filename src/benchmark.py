
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.predict import predict_one, predict_batch


INPUT_FILE = Path("data/processed/orders_model.csv")
OUTPUT_FILE = Path("data/processed/benchmark_predictions.csv")
REPORT_FILE = Path("docs/performance_report.md")


def run_benchmark():

    df = pd.read_csv(INPUT_FILE)

    # Load the first 100 records for individual predictions.
    sample = df.head(100)

    individual_probabilities = []

    start = time.perf_counter()

    for _, row in sample.iterrows():
        result = predict_one(row.to_dict(), version="v2")
        individual_probabilities.append(
            result["refund_probability"]
        )

    individual_total = time.perf_counter() - start
    individual_average_ms = (
        individual_total / len(sample)
    ) * 1000

    # Run batch prediction on the complete dataset.
    batch_start = time.perf_counter()

    batch_result = predict_batch(
        INPUT_FILE,
        OUTPUT_FILE,
        version="v2",
    )

    batch_total = time.perf_counter() - batch_start
    batch_per_order_ms = (
        batch_total / len(batch_result)
    ) * 1000

    # Compare first 100 individual predictions with batch results.
    individual_array = np.array(individual_probabilities)

    batch_array = batch_result[
        "refund_probability"
    ].head(100).to_numpy()

    max_difference = float(
        np.max(np.abs(individual_array - batch_array))
    )

    consistency_passed = max_difference < 1e-9

    report = {
        "dataset_rows": len(df),
        "individual_sample_size": len(sample),
        "individual_total_seconds": round(individual_total, 6),
        "individual_average_ms": round(individual_average_ms, 6),
        "batch_total_seconds": round(batch_total, 6),
        "batch_per_order_ms": round(batch_per_order_ms, 6),
        "max_probability_difference": max_difference,
        "consistency_tolerance": 1e-9,
        "consistency_passed": consistency_passed,
        "batch_output": str(OUTPUT_FILE),
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        "# Prediction Performance Report\n\n"
        "## Benchmark results\n\n"
        f"- Dataset rows: {len(df)}\n"
        f"- Individual predictions measured: {len(sample)}\n"
        f"- Individual average latency: "
        f"{individual_average_ms:.6f} ms/order\n"
        f"- Batch prediction total time: "
        f"{batch_total:.6f} seconds\n"
        f"- Batch average latency: "
        f"{batch_per_order_ms:.6f} ms/order\n"
        f"- Maximum probability difference: "
        f"{max_difference:.12g}\n"
        f"- Consistency tolerance: 1e-9\n"
        f"- Consistency check: "
        f"{'PASS' if consistency_passed else 'FAIL'}\n\n"
        "## Methodology\n\n"
        "- Model version: v2\n"
        "- Individual prediction: first 100 engineered records.\n"
        "- Batch prediction: complete engineered dataset.\n"
        "- Predictions compared: first 100 records.\n"
        "- Timing includes model loading and file I/O where applicable.\n",
        encoding="utf-8",
    )

    print("PREDICTION BENCHMARK")
    print("--------------------")
    print(json.dumps(report, indent=4))
    print(
        "\nConsistency:",
        "PASS" if consistency_passed else "FAIL",
    )
    print("Report saved:", REPORT_FILE.resolve())


if __name__ == "__main__":
    run_benchmark()
