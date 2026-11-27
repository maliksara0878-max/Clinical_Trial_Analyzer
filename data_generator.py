
import numpy as np
import pandas as pd
from pathlib import Path


def generate_trial_data(
    n_per_group=100,
    seed=42,
    drug_effect=-10,
    dropout_rate=0.10
):
    """
    Generate simulated clinical trial patient data.

    Lower clinical scores indicate better outcomes.

    Drug effect:
        Negative values represent additional improvement
        in the Drug group compared with Placebo.
    """

    # Reproducible random numbers
    rng = np.random.default_rng(seed)

    total_patients = n_per_group * 2

    # Create patient IDs
    patient_ids = [
        f"P{i:04d}"
        for i in range(1, total_patients + 1)
    ]

    # Randomize treatment assignment
    treatment_groups = np.array(
        ["Drug"] * n_per_group +
        ["Placebo"] * n_per_group
    )

    rng.shuffle(treatment_groups)

    # Patient demographics
    age = rng.normal(
        loc=50,
        scale=12,
        size=total_patients
    )

    age = np.clip(age, 18, 80).round().astype(int)

    sex = rng.choice(
        ["Male", "Female"],
        size=total_patients
    )

    # Baseline clinical measurement
    baseline_score = rng.normal(
        loc=100,
        scale=20,
        size=total_patients
    )

    # Individual patient variation
    patient_variability = rng.normal(
        loc=0,
        scale=8,
        size=total_patients
    )

    # Follow-up measurements
    week4_score = (
        baseline_score
        - 3
        + patient_variability
        + rng.normal(0, 8, total_patients)
    )

    week8_score = (
        baseline_score
        - 5
        + patient_variability
        + rng.normal(0, 8, total_patients)
    )

    week12_score = (
        baseline_score
        - 5
        + patient_variability
        + rng.normal(0, 8, total_patients)
    )

    # Apply treatment effect to Drug group
    drug_mask = treatment_groups == "Drug"

    week4_score[drug_mask] += drug_effect * 0.30
    week8_score[drug_mask] += drug_effect * 0.60
    week12_score[drug_mask] += drug_effect

    # Simulate dropout
    dropout = rng.random(total_patients) < dropout_rate

    # Dropout reasons
    dropout_reason = []

    for did_dropout in dropout:

        if did_dropout:
            reason = rng.choice([
                "Lost to follow-up",
                "Adverse event",
                "Withdrawal of consent",
                "Other"
            ])

            dropout_reason.append(reason)

        else:
            dropout_reason.append("None")

    # Simulate missing follow-up data for dropouts
    week4_score[dropout] = np.nan
    week8_score[dropout] = np.nan
    week12_score[dropout] = np.nan

    # Create DataFrame
    data = pd.DataFrame({
        "patient_id": patient_ids,
        "treatment_group": treatment_groups,
        "age": age,
        "sex": sex,
        "baseline_score": baseline_score.round(2),
        "week4_score": week4_score.round(2),
        "week8_score": week8_score.round(2),
        "week12_score": week12_score.round(2),
        "dropout": dropout,
        "dropout_reason": dropout_reason
    })

    # Calculate Week 12 change from baseline
    data["week12_change"] = (
        data["week12_score"]
        - data["baseline_score"]
    ).round(2)

    return data


def save_trial_data(
    data,
    output_path="data/simulated_trial.csv"
):

    output_path = Path(output_path)

    # Ensure the destination directory exists
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        output_path,
        index=False
    )

    print(f"\nDataset saved successfully: {output_path}")


if __name__ == "__main__":

    trial_data = generate_trial_data(
        n_per_group=100,
        seed=42,
        drug_effect=-10,
        dropout_rate=0.10
    )

    save_trial_data(trial_data)

    print("\nFirst 10 patients:")
    print(trial_data.head(10))

    print("\nDataset shape:")
    print(trial_data.shape)

    print("\nTreatment group counts:")
    print(trial_data["treatment_group"].value_counts())

    print("\nDropout counts:")
    print(trial_data.groupby("treatment_group")["dropout"].sum())

    print("\nPhase 1 data generation completed!")
