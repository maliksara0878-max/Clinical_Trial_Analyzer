
import pandas as pd
import numpy as np
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "simulated_trial.csv"


def load_trial_data(path=DATA_PATH):
    """Load clinical trial dataset."""

    data = pd.read_csv(path)

    print("Dataset loaded successfully.")

    return data


def validate_data(data):
    """Perform basic validation checks."""

    print("\n" + "=" * 60)
    print("CLINICAL TRIAL DATA VALIDATION")
    print("=" * 60)

    # Dataset dimensions
    print("\nDataset dimensions:")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")

    # Required columns
    required_columns = [
        "patient_id",
        "treatment_group",
        "age",
        "sex",
        "baseline_score",
        "week4_score",
        "week8_score",
        "week12_score",
        "dropout",
        "dropout_reason",
        "week12_change"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        print("\nMissing required columns:")
        print(missing_columns)

    else:
        print("\nAll required columns are present.")

    # Duplicate patient IDs
    duplicate_ids = data["patient_id"].duplicated().sum()

    print("\nDuplicate patient IDs:")
    print(duplicate_ids)

    # Treatment group validation
    valid_groups = ["Drug", "Placebo"]

    invalid_groups = data[
        ~data["treatment_group"].isin(valid_groups)
    ]

    print("\nInvalid treatment group records:")
    print(len(invalid_groups))

    # Age validation
    invalid_age = data[
        (data["age"] < 18) |
        (data["age"] > 80)
    ]

    print("\nInvalid ages:")
    print(len(invalid_age))

    # Dropout validation
    invalid_dropout = data[
        ~data["dropout"].isin([True, False])
    ]

    print("\nInvalid dropout values:")
    print(len(invalid_dropout))

    # Dropout and missing follow-up consistency
    dropout_missing_check = data[
        data["dropout"] &
        data["week12_score"].notna()
    ]

    print("\nDropouts with non-missing Week 12 score:")
    print(len(dropout_missing_check))

    return {
        "duplicate_ids": duplicate_ids,
        "missing_columns": missing_columns,
        "invalid_groups": len(invalid_groups),
        "invalid_age": len(invalid_age),
        "invalid_dropout": len(invalid_dropout)
    }


def missing_data_report(data):
    """Report missing values."""

    print("\n" + "=" * 60)
    print("MISSING DATA REPORT")
    print("=" * 60)

    missing_count = data.isnull().sum()

    missing_percentage = (
        data.isnull().mean() * 100
    ).round(2)

    report = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percentage": missing_percentage
    })

    print(report)

    return report


def dropout_analysis(data):
    """Analyze participant dropout by group."""

    print("\n" + "=" * 60)
    print("DROPOUT ANALYSIS")
    print("=" * 60)

    dropout_summary = data.groupby(
        "treatment_group"
    ).agg(
        Total_Participants=("patient_id", "count"),
        Dropouts=("dropout", "sum")
    )

    dropout_summary["Completed"] = (
        dropout_summary["Total_Participants"]
        - dropout_summary["Dropouts"]
    )

    dropout_summary["Dropout_Rate_Percent"] = (
        dropout_summary["Dropouts"]
        / dropout_summary["Total_Participants"]
        * 100
    ).round(2)

    print(dropout_summary)

    print("\nDropout reasons:")

    dropout_reasons = data[
        data["dropout"] == True
    ]["dropout_reason"].value_counts()

    print(dropout_reasons)

    return dropout_summary


def detect_outliers(data, column):
    """Detect outliers using the IQR method."""

    values = data[column].dropna()

    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = data[
        (data[column] < lower_bound) |
        (data[column] > upper_bound)
    ]

    print(f"\nOutlier analysis: {column}")

    print(f"Q1: {Q1:.2f}")
    print(f"Q3: {Q3:.2f}")
    print(f"IQR: {IQR:.2f}")
    print(f"Lower bound: {lower_bound:.2f}")
    print(f"Upper bound: {upper_bound:.2f}")
    print(f"Outlier count: {len(outliers)}")

    return outliers


def save_reports(
    data,
    missing_report,
    dropout_summary,
    outlier_records
):
    """Save Phase 2 reports."""

    report_directory = PROJECT_ROOT / "reports"

    report_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save missing data report
    missing_report.to_csv(
        report_directory / "missing_data_report.csv"
    )

    # Save dropout summary
    dropout_summary.to_csv(
        report_directory / "dropout_summary.csv"
    )

    # Save detected outliers
    outlier_records.to_csv(
        report_directory / "outlier_records.csv",
        index=False
    )

    # Preserve all original records, including missing outcomes
    data.to_csv(
        PROJECT_ROOT / "data" / "validated_trial.csv",
        index=False
    )

    print("\nReports saved successfully.")

    print(f"Report folder: {report_directory}")


def run_data_cleaning():

    # Load dataset
    data = load_trial_data()

    # Validation
    validation_results = validate_data(data)

    # Missing data
    missing_report = missing_data_report(data)

    # Dropout analysis
    dropout_summary = dropout_analysis(data)

    # Outlier analysis
    baseline_outliers = detect_outliers(
        data,
        "baseline_score"
    )

    week12_outliers = detect_outliers(
        data,
        "week12_score"
    )

    # Combine outliers
    outlier_records = pd.concat([
        baseline_outliers.assign(
            Outlier_Column="baseline_score"
        ),
        week12_outliers.assign(
            Outlier_Column="week12_score"
        )
    ])

    # Save reports
    save_reports(
        data,
        missing_report,
        dropout_summary,
        outlier_records
    )

    print("\n" + "=" * 60)
    print("PHASE 2 DATA QUALITY ANALYSIS COMPLETED")
    print("=" * 60)

    return data


if __name__ == "__main__":

    run_data_cleaning()
