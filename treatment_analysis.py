
import pandas as pd
import numpy as np

from pathlib import Path
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "validated_trial.csv"

REPORT_PATH = PROJECT_ROOT / "reports" / "treatment_effect_report.csv"


def cohens_d(group1, group2):

    n1 = len(group1)
    n2 = len(group2)

    sd1 = group1.std(ddof=1)
    sd2 = group2.std(ddof=1)

    pooled_sd = np.sqrt(
        ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2)
        / (n1 + n2 - 2)
    )

    if pooled_sd == 0:
        return 0

    return (group1.mean() - group2.mean()) / pooled_sd


def interpret_effect_size(d):

    d = abs(d)

    if d < 0.2:
        return "Very small effect"

    elif d < 0.5:
        return "Small effect"

    elif d < 0.8:
        return "Medium effect"

    else:
        return "Large effect"


def mean_difference_ci(group1, group2, confidence=0.95):

    result = stats.ttest_ind(
        group1,
        group2,
        equal_var=False
    )

    # Welch confidence interval
    n1 = len(group1)
    n2 = len(group2)

    mean_difference = group1.mean() - group2.mean()

    var1 = group1.var(ddof=1)
    var2 = group2.var(ddof=1)

    se = np.sqrt(
        var1 / n1 + var2 / n2
    )

    df_numerator = (
        var1 / n1 + var2 / n2
    ) ** 2

    df_denominator = (
        (var1 / n1) ** 2 / (n1 - 1)
        +
        (var2 / n2) ** 2 / (n2 - 1)
    )

    df = df_numerator / df_denominator

    alpha = 1 - confidence

    critical_value = stats.t.ppf(
        1 - alpha / 2,
        df
    )

    lower = mean_difference - critical_value * se
    upper = mean_difference + critical_value * se

    return lower, upper


def analyze_treatment_effect():

    print("=" * 75)
    print("CLINICAL TRIAL TREATMENT EFFECT ANALYSIS")
    print("=" * 75)

    data = pd.read_csv(DATA_PATH)

    # Remove patients with missing Week 12 change
    analysis_data = data.dropna(
        subset=["week12_change"]
    ).copy()

    drug = analysis_data.loc[
        analysis_data["treatment_group"] == "Drug",
        "week12_change"
    ]

    placebo = analysis_data.loc[
        analysis_data["treatment_group"] == "Placebo",
        "week12_change"
    ]

    print("\nParticipants included in analysis:")
    print(f"Drug: {len(drug)}")
    print(f"Placebo: {len(placebo)}")

    print("\nDescriptive statistics:")
    print(f"Drug mean: {drug.mean():.2f}")
    print(f"Drug SD: {drug.std(ddof=1):.2f}")

    print(f"Placebo mean: {placebo.mean():.2f}")
    print(f"Placebo SD: {placebo.std(ddof=1):.2f}")

    mean_difference = drug.mean() - placebo.mean()

    print(
        f"\nMean difference (Drug - Placebo): "
        f"{mean_difference:.2f}"
    )

    # 1. Independent t-test
    independent_result = stats.ttest_ind(
        drug,
        placebo,
        equal_var=True
    )

    print("\n" + "=" * 75)
    print("1. INDEPENDENT T-TEST")
    print("=" * 75)

    print(
        f"T-statistic: "
        f"{independent_result.statistic:.4f}"
    )

    print(
        f"P-value: "
        f"{independent_result.pvalue:.4f}"
    )

    # 2. Welch's t-test
    welch_result = stats.ttest_ind(
        drug,
        placebo,
        equal_var=False
    )

    print("\n" + "=" * 75)
    print("2. WELCH'S T-TEST")
    print("=" * 75)

    print(
        f"T-statistic: "
        f"{welch_result.statistic:.4f}"
    )

    print(
        f"P-value: "
        f"{welch_result.pvalue:.4f}"
    )

    # Confidence interval
    lower_ci, upper_ci = mean_difference_ci(
        drug,
        placebo
    )

    print("\n95% Confidence Interval:")
    print(f"Lower bound: {lower_ci:.2f}")
    print(f"Upper bound: {upper_ci:.2f}")

    # 3. Mann-Whitney U
    mann_result = stats.mannwhitneyu(
        drug,
        placebo,
        alternative="two-sided"
    )

    print("\n" + "=" * 75)
    print("3. MANN-WHITNEY U TEST")
    print("=" * 75)

    print(f"U statistic: {mann_result.statistic:.2f}")
    print(f"P-value: {mann_result.pvalue:.4f}")

    # 4. Normality tests
    print("\n" + "=" * 75)
    print("4. NORMALITY CHECKS")
    print("=" * 75)

    drug_normality = stats.shapiro(drug)
    placebo_normality = stats.shapiro(placebo)

    print("\nDrug group:")
    print(f"Shapiro statistic: {drug_normality.statistic:.4f}")
    print(f"P-value: {drug_normality.pvalue:.4f}")

    print("\nPlacebo group:")
    print(f"Shapiro statistic: {placebo_normality.statistic:.4f}")
    print(f"P-value: {placebo_normality.pvalue:.4f}")

    # 5. Cohen's d
    d = cohens_d(
        drug,
        placebo
    )

    print("\n" + "=" * 75)
    print("5. EFFECT SIZE")
    print("=" * 75)

    print(f"Cohen's d: {d:.4f}")
    print(f"Interpretation: {interpret_effect_size(d)}")

    # 6. Paired t-test within Drug group
    drug_patients = data[
        data["treatment_group"] == "Drug"
    ]

    paired_drug = drug_patients[
        ["baseline_score", "week12_score"]
    ].dropna()

    paired_result = stats.ttest_rel(
        paired_drug["baseline_score"],
        paired_drug["week12_score"]
    )

    print("\n" + "=" * 75)
    print("6. PAIRED T-TEST: DRUG GROUP")
    print("=" * 75)

    print(
        f"Patients analyzed: "
        f"{len(paired_drug)}"
    )

    print(
        f"Baseline mean: "
        f"{paired_drug['baseline_score'].mean():.2f}"
    )

    print(
        f"Week 12 mean: "
        f"{paired_drug['week12_score'].mean():.2f}"
    )

    print(
        f"T-statistic: "
        f"{paired_result.statistic:.4f}"
    )

    print(
        f"P-value: "
        f"{paired_result.pvalue:.4f}"
    )

    # 7. Paired t-test within Placebo group
    placebo_patients = data[
        data["treatment_group"] == "Placebo"
    ]

    paired_placebo = placebo_patients[
        ["baseline_score", "week12_score"]
    ].dropna()

    paired_placebo_result = stats.ttest_rel(
        paired_placebo["baseline_score"],
        paired_placebo["week12_score"]
    )

    print("\n" + "=" * 75)
    print("7. PAIRED T-TEST: PLACEBO GROUP")
    print("=" * 75)

    print(
        f"Patients analyzed: "
        f"{len(paired_placebo)}"
    )

    print(
        f"Baseline mean: "
        f"{paired_placebo['baseline_score'].mean():.2f}"
    )

    print(
        f"Week 12 mean: "
        f"{paired_placebo['week12_score'].mean():.2f}"
    )

    print(
        f"T-statistic: "
        f"{paired_placebo_result.statistic:.4f}"
    )

    print(
        f"P-value: "
        f"{paired_placebo_result.pvalue:.4f}"
    )

    # Plain language result
    print("\n" + "=" * 75)
    print("PLAIN-LANGUAGE INTERPRETATION")
    print("=" * 75)

    if welch_result.pvalue < 0.05:

        print(
            "There is statistical evidence of a difference "
            "between the Drug and Placebo groups."
        )

    else:

        print(
            "The analysis did not find statistically significant "
            "evidence of a difference between Drug and Placebo."
        )

    print(
        f"\nEstimated mean difference: "
        f"{mean_difference:.2f}"
    )

    print(
        f"95% CI: "
        f"({lower_ci:.2f}, {upper_ci:.2f})"
    )

    print(
        f"Cohen's d: "
        f"{d:.3f}"
    )

    # Save report
    report = pd.DataFrame([{
        "Drug_N": len(drug),
        "Placebo_N": len(placebo),
        "Drug_Mean": drug.mean(),
        "Placebo_Mean": placebo.mean(),
        "Mean_Difference": mean_difference,
        "Independent_T_P_Value": independent_result.pvalue,
        "Welch_T_P_Value": welch_result.pvalue,
        "Mann_Whitney_P_Value": mann_result.pvalue,
        "CI_Lower": lower_ci,
        "CI_Upper": upper_ci,
        "Cohen_D": d,
        "Drug_Shapiro_P": drug_normality.pvalue,
        "Placebo_Shapiro_P": placebo_normality.pvalue
    }])

    report.to_csv(
        REPORT_PATH,
        index=False
    )

    print("\nReport saved:")
    print(REPORT_PATH)

    print("\n" + "=" * 75)
    print("PHASE 4 TREATMENT ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":

    analyze_treatment_effect()
