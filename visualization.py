import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "simulated_trial.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# ==========================================
# 1. PARTICIPANT DISTRIBUTION CHART
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="treatment_group",
    hue="treatment_group"
)

plt.title("Participant Distribution by Treatment Group")
plt.xlabel("Treatment Group")
plt.ylabel("Number of Participants")

plt.tight_layout()

plt.savefig(REPORT_DIR / "participant_distribution.png", dpi=300)
plt.show()


# ==========================================
# 2. DROPOUT RATE CHART
# ==========================================

dropout_data = df.groupby("treatment_group")["dropout"].mean() * 100

plt.figure(figsize=(8, 5))

dropout_data.plot(kind="bar")

plt.title("Dropout Rate by Treatment Group")
plt.xlabel("Treatment Group")
plt.ylabel("Dropout Rate (%)")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(REPORT_DIR / "dropout_rate.png", dpi=300)
plt.show()


# ==========================================
# 3. PRINT SUMMARY
# ==========================================

print("\nVisualization 1 completed: Participant Distribution")
print("Visualization 2 completed: Dropout Rate")

print("\nDropout Rates:")
print(dropout_data)

# ==========================================
# 3. BASELINE BALANCE VISUALIZATION
# ==========================================

baseline_variables = ["age", "baseline_score"]

baseline_summary = df.groupby("treatment_group")[baseline_variables].mean()

print("\nBaseline Group Means:")
print(baseline_summary)


# Create baseline balance charts
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Age comparison
sns.barplot(
    data=df,
    x="treatment_group",
    y="age",
    hue="treatment_group",
    ax=axes[0]
)

axes[0].set_title("Baseline Age Comparison")
axes[0].set_xlabel("Treatment Group")
axes[0].set_ylabel("Mean Age")


# Baseline score comparison
sns.barplot(
    data=df,
    x="treatment_group",
    y="baseline_score",
    hue="treatment_group",
    ax=axes[1]
)

axes[1].set_title("Baseline Score Comparison")
axes[1].set_xlabel("Treatment Group")
axes[1].set_ylabel("Mean Baseline Score")


plt.tight_layout()

plt.savefig(
    REPORT_DIR / "baseline_balance.png",
    dpi=300
)

plt.show()

print("\nVisualization 3 completed: Baseline Balance")

# ==========================================
# 4. TREATMENT EFFECT COMPARISON
# ==========================================

# Calculate Week 12 change for each group
treatment_summary = df.groupby("treatment_group")["week12_change"].agg(
    ["mean", "std", "count"]
)

print("\nTreatment Effect Summary:")
print(treatment_summary)


# Create treatment effect graph
plt.figure(figsize=(9, 6))

sns.barplot(
    data=df,
    x="treatment_group",
    y="week12_change",
    hue="treatment_group",
    errorbar="sd"
)

plt.axhline(0, linestyle="--")

plt.title("Week 12 Score Change by Treatment Group")
plt.xlabel("Treatment Group")
plt.ylabel("Mean Change from Baseline")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "treatment_effect_comparison.png",
    dpi=300
)

plt.show()

print("\nVisualization 4 completed: Treatment Effect Comparison")

# ==========================================
# 5. SCORE PROGRESSION OVER TIME
# ==========================================

score_columns = [
    "baseline_score",
    "week4_score",
    "week8_score",
    "week12_score"
]

# Calculate mean scores for each treatment group
progression = df.groupby("treatment_group")[score_columns].mean()

print("\nScore Progression Summary:")
print(progression)


# Create progression graph
plt.figure(figsize=(10, 6))

for group in progression.index:
    plt.plot(
        ["Baseline", "Week 4", "Week 8", "Week 12"],
        progression.loc[group].values,
        marker="o",
        linewidth=2,
        label=group
    )

plt.title("Clinical Trial Score Progression Over 12 Weeks")
plt.xlabel("Study Period")
plt.ylabel("Mean Score")

plt.legend(title="Treatment Group")
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "score_progression.png",
    dpi=300
)

plt.show()

print("\nVisualization 5 completed: Score Progression")