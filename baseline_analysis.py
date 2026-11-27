
import pandas as pd
import numpy as np

from pathlib import Path
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "validated_trial.csv"

REPORT_PATH = PROJECT_ROOT / "reports" / "baseline_balance_report.csv"


def calculate_smd(group1, group2):
    """
    Calculate standardized mean difference (SMD)
    for a continuous variable.
    """

    mean1 = group1.mean()
    mean2 = group2.mean()

    std1 = group1.std(ddof=1)
    std2 = group2.std(ddof=1)

    pooled_sd = np.sqrt(
        (std1**2 + std2**2) / 2
    )

    if pooled_sd == 0:
        return 0

    smd = (mean1 - mean2) / pooled_sd

    return smd


def interpret_smd(smd):
    """Interpret standardized mean difference."""

    absolute_smd = abs(smd)

    if absolute_smd < 0.10:
        return "Well balanced"

    elif absolute_smd < 0.20:
        return "Mild imbalance"

    else:
        return "Potential imbalance"


def analyze_continuous_variable(
    data,
    variable,
    group1="Drug",
    group2="Placebo"
):

    drug = data.loc[
        data["treatment_group"] == group1,
        variable
    ].dropna()

    placebo = data.loc[
        data["treatment_group"] == group2,
        variable
    ].dropna()

    # Descriptive statistics
    drug_mean = drug.mean()
    drug_sd = drug.std(ddof=1)

    placebo_mean = placebo.mean()
    placebo_sd = placebo.std(ddof=1)

    # Welch's independent samples t-test
    test_result = stats.ttest_ind(
        drug,
        placebo,
        equal_var=False
    )

    # Standardized Mean Difference
    smd = calculate_smd(
        drug,
        placebo
    )

    balance_interpretation = interpret_smd(smd)

    result = {
        "Variable": variable,
        "Drug_N": len(drug),
        "Drug_Mean": drug_mean,
        "Drug_SD": drug_sd,
        "Placebo_N": len(placebo),
        "Placebo_Mean": placebo_mean,
        "Placebo_SD": placebo_sd,
        "Mean_Difference": drug_mean - placebo_mean,
        "Welch_T_Statistic": test_result.statistic,
        "P_Value": test_result.pvalue,
        "SMD": smd,
        "Balance": balance_interpretation
    }

    print("\n" + "=" * 70)
    print(f"BASELINE ANALYSIS: {variable}")
    print("=" * 70)

    print(f"\nDrug mean: {drug_mean:.2f}")
    print(f"Drug SD: {drug_sd:.2f}")

    print(f"\nPlacebo mean: {placebo_mean:.2f}")
    print(f"Placebo SD: {placebo_sd:.2f}")

    print(
        f"\nMean difference (Drug - Placebo): "
        f"{drug_mean - placebo_mean:.2f}"
    )

    print(
        f"\nWelch t-test statistic: "
        f"{test_result.statistic:.3f}"
    )

    print(
        f"Welch t-test p-value: "
        f"{test_result.pvalue:.4f}"
    )

    print(f"\nSMD: {smd:.3f}")

    print(
        f"Balance interpretation: "
        f"{balance_interpretation}"
    )

    return result


def analyze_categorical_variable(
    data,
    variable,
    group1="Drug",
    group2="Placebo"
):

    print("\n" + "=" * 70)
    print(f"BASELINE CATEGORICAL ANALYSIS: {variable}")
    print("=" * 70)

    # Cross-tabulation
    table = pd.crosstab(
        data["treatment_group"],
        data[variable]
    )

    print("\nCounts:")
    print(table)

    # Percentages
    percentage_table = pd.crosstab(
        data["treatment_group"],
        data[variable],
        normalize="index"
    ) * 100

    print("\nPercentages:")
    print(percentage_table.round(2))

    # Chi-square test
    chi2, p_value, degrees_freedom, expected = (
        stats.chi2_contingency(table)
    )

    print("\nChi-square test:")
    print(f"Chi-square statistic: {chi2:.3f}")
    print(f"Degrees of freedom: {degrees_freedom}")
    print(f"P-value: {p_value:.4f}")

    # Cramer's V
    n = table.to_numpy().sum()

    minimum_dimension = min(
        table.shape[0] - 1,
        table.shape[1] - 1
    )

    if minimum_dimension > 0 and n > 0:

        cramer_v = np.sqrt(
            chi2 / (
                n * minimum_dimension
            )
        )

    else:
        cramer_v = 0

    print(f"\nCramer's V: {cramer_v:.3f}")

    return {
        "Variable": variable,
        "Chi_Square": chi2,
        "Degrees_Freedom": degrees_freedom,
        "P_Value": p_value,
        "Cramers_V": cramer_v
    }


def run_baseline_analysis():

    print("=" * 70)
    print("       CLINICAL TRIAL BASELINE BALANCE ANALYSIS")
    print("=" * 70)

    # Load validated data
    data = pd.read_csv(DATA_PATH)

    print("\nDataset loaded.")
    print(f"Total participants: {len(data)}")

    print("\nGroup sizes:")
    print(
        data["treatment_group"].value_counts()
    )

    # Continuous variable analyses
    age_result = analyze_continuous_variable(
        data,
        "age"
    )

    baseline_result = analyze_continuous_variable(
        data,
        "baseline_score"
    )

    # Categorical variable analysis
    sex_result = analyze_categorical_variable(
        data,
        "sex"
    )

    # Create summary report
    report = pd.DataFrame([
        age_result,
        baseline_result
    ])

    # Save continuous results
    report.to_csv(
        REPORT_PATH,
        index=False
    )

    print("\n" + "=" * 70)
    print("BASELINE BALANCE SUMMARY")
    print("=" * 70)

    print(
        report[
            [
                "Variable",
                "Mean_Difference",
                "P_Value",
                "SMD",
                "Balance"
            ]
        ].to_string(index=False)
    )

    print("\nBaseline analysis report saved:")
    print(REPORT_PATH)

    print("\n" + "=" * 70)
    print("PHASE 3 BASELINE ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":

    run_baseline_analysis()
