
from pathlib import Path

import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"


def read_orders():
    """Load the raw orders dataset."""
    file_path = RAW_DATA_DIR / "orders.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Orders file not found: {file_path}")

    return pd.read_csv(file_path)


def read_tickets():
    """Load the raw support tickets dataset."""
    file_path = RAW_DATA_DIR / "tickets.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Tickets file not found: {file_path}")

    return pd.read_csv(file_path)


def audit_orders(df):
    """Return a structured audit of the orders dataset."""
    return {
        "shape": df.shape,
        "data_types": df.dtypes.astype(str),
        "missing_values": df.isnull().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe(),
    }


def write_data_audit_report(audit):
    """Generate docs/data_audit.md using actual audit results."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    report = f"""# Data Audit Report

## 1. Dataset Overview

- Number of rows: {audit['shape'][0]}
- Number of columns: {audit['shape'][1]}
- Exact duplicate rows: {audit['duplicate_rows']}

## 2. Data Types

```text
{audit['data_types'].to_string()}
```

## 3. Missing Values

```text
{audit['missing_values'].to_string()}
```

## 4. Numerical Summary

```text
{audit['numeric_summary'].to_string()}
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
"""

    report_path = DOCS_DIR / "data_audit.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"Audit report saved to: {report_path}")


def clean_orders(df):
    """Clean orders while preserving valid outlier records."""

    # Remove exact duplicate rows
    cleaned = df.drop_duplicates().copy()

    # Convert date strings into datetime
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y",
        errors="raise",
    )

    # Median imputation for missing numerical values
    for column in ["restaurant_rating", "customer_age"]:
        median_value = cleaned[column].median()
        cleaned[column] = cleaned[column].fillna(median_value)

    # IQR-based high-value order flag
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + (1.5 * iqr)

    cleaned["is_high_value_order"] = (
        cleaned["order_value_inr"] > upper_bound
    )

    # Save cleaned dataset
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DATA_DIR / "orders_clean.csv"
    cleaned.to_csv(output_path, index=False)

    print(f"Cleaned dataset saved to: {output_path}")
    print(f"Rows after duplicate removal: {len(cleaned)}")
    print("Remaining missing values:", int(cleaned.isnull().sum().sum()))
    print("Unique order IDs:", cleaned["order_id"].nunique())
    print(
        "High-value orders flagged:",
        int(cleaned["is_high_value_order"].sum()),
    )

    return cleaned



def perform_eda(df):
    """
    Perform exploratory data analysis on cleaned orders.
    Returns actual statistics for the EDA report.
    """

    analysis_columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]

    # Five-number summary
    five_number = df[analysis_columns].describe().loc[
        ["min", "25%", "50%", "75%", "max"]
    ]

    # Skewness
    skewness = df[analysis_columns].skew().sort_values(
        key=lambda values: values.abs(),
        ascending=False,
    )

    # IQR outlier counts
    outlier_counts = {}

    for column in analysis_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        count = (
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ).sum()

        outlier_counts[column] = int(count)

    # Correlations with refund target
    numeric_df = df.select_dtypes(include="number")

    refund_correlations = (
        numeric_df.corr()["refund_requested"]
        .drop("refund_requested")
        .sort_values(key=lambda values: values.abs(), ascending=False)
    )

    # Refund rates by categorical groups
    group_columns = [
        "city_tier",
        "payment_mode",
        "weather",
    ]

    refund_rates = {}

    for column in group_columns:
        refund_rates[column] = (
            df.groupby(column, observed=True)["refund_requested"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "refund_rate", "count": "orders"})
        )

    return {
        "five_number": five_number,
        "skewness": skewness,
        "outlier_counts": outlier_counts,
        "refund_correlations": refund_correlations,
        "refund_rates": refund_rates,
    }


def write_eda_report(eda):
    """Generate docs/eda_findings.md using actual EDA results."""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    most_skewed = eda["skewness"].index[0]
    skew_value = eda["skewness"].iloc[0]

    report = f"""# Exploratory Data Analysis

## 1. Five-Number Summary

{eda['five_number'].to_string()}

## 2. Skewness Analysis

{eda['skewness'].to_string()}

The most skewed column among the four analysed variables is
`{most_skewed}`, with skewness {skew_value:.4f}.

A positive skew indicates a longer right tail, while a negative
skew indicates a longer left tail. The distribution should be
interpreted alongside its descriptive statistics.

## 3. IQR Outlier Counts

"""

    for column, count in eda["outlier_counts"].items():
        report += f"- {column}: {count} outliers\n"

    report += "\n## 4. Correlation with Refund Requests\n\n"
    report += eda["refund_correlations"].to_string()
    report += "\n\n## 5. Refund Rates by Group\n"

    for column, result in eda["refund_rates"].items():
        report += f"\n### {column}\n\n"
        report += result.to_string(float_format=lambda x: f"{x:.4f}")
        report += "\n"

    report += """
## 6. Business Interpretation

- Correlation indicates association, not causation.
- Refund rates across city tiers may reveal geographical differences.
- Payment-mode refund rates may help identify payment-related patterns.
- Weather-related refund rates may reveal delivery disruption patterns.
- Outliers are retained because extreme values may be legitimate orders.
"""

    report_path = DOCS_DIR / "eda_findings.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"EDA report saved to: {report_path}")


if __name__ == "__main__":
    # Load and audit raw orders
    raw_orders = read_orders()
    audit = audit_orders(raw_orders)
    write_data_audit_report(audit)

    # Clean orders and save the processed dataset
    cleaned_orders = clean_orders(raw_orders)

    # Generate exploratory data analysis
    eda_results = perform_eda(cleaned_orders)
    write_eda_report(eda_results)

    print("\nData processing completed successfully.")