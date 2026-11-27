
from src.data_generator import generate_trial_data, save_trial_data


def main():

    print("=" * 60)
    print("             CLINICAL TRIAL ANALYZER")
    print("=" * 60)

    print("\nGenerating simulated clinical trial data...")

    # Generate 200 participants
    data = generate_trial_data(
        n_per_group=100,
        seed=42,
        drug_effect=-10,
        dropout_rate=0.10
    )

    # Save generated dataset
    save_trial_data(
        data,
        "data/simulated_trial.csv"
    )

    print("\nTrial generated successfully!")

    print("\nTotal participants:")
    print(len(data))

    print("\nParticipants per treatment group:")
    print(data["treatment_group"].value_counts())

    print("\nDropouts per treatment group:")
    print(data.groupby("treatment_group")["dropout"].sum())

    print("\nFirst 10 patient records:")
    print(data.head(10).to_string(index=False))

    print("\n" + "=" * 60)
    print("           PHASE 1 COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
