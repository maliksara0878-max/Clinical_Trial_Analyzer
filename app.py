import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from scipy import stats
except ImportError:
    stats = None

# ============================== CONFIG ==============================
st.set_page_config(page_title="Clinical Trial Analyzer", page_icon="🧬", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "simulated_trial.csv"

# ============================== STYLE ==============================
st.markdown("""
<style>
/* V1.2 DISTINCT LIGHT CLINICAL DESIGN */
.stApp { background: #F4F7FB; color: #243247; }
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #102A43 0%, #163B57 100%); border-right: 0; }
[data-testid="stSidebar"] * { color: #F2F7FC !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .45rem .6rem; border-radius: 8px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,.12); }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.2); }
h1, h2, h3, h4 { color: #19344D !important; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #DFE7EF; padding: 18px 20px; border-radius: 14px; box-shadow: 0 5px 18px rgba(20,50,80,.06); }
[data-testid="stMetricLabel"] { color: #60758A !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #087E8B !important; font-weight: 750; }
[data-testid="stMetricDelta"] { font-size: .9rem; }
[data-testid="stDataFrame"] { background: white; border: 1px solid #DDE6EF; border-radius: 12px; overflow: hidden; }
[data-testid="stTable"] { background: white; }
[data-testid="stPlotlyChart"], [data-testid="stImage"] { border-radius: 12px; }
.stButton button, .stDownloadButton button { border-radius: 9px; border: 1px solid #087E8B; background: #087E8B; color: white; font-weight: 600; }
.stButton button:hover, .stDownloadButton button:hover { background: #066875; border-color: #066875; color: white; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div { border-radius: 9px; background: white; }
hr { border-color: #DCE5ED; }
[data-testid="stAlert"] { border-radius: 12px; }
.hero-card { background: linear-gradient(115deg,#12344D,#087E8B); padding: 1.25rem 1.5rem; border-radius: 16px; color: white; margin: .2rem 0 1rem 0; box-shadow: 0 8px 24px rgba(8,126,139,.15); }
.hero-card h1 { color: white !important; margin: 0; font-size: 1.75rem; }
.hero-card p { color: #E4F4F7; margin: .4rem 0 0 0; }
.section-note { color: #657B8E; font-size: .95rem; }
</style>
""", unsafe_allow_html=True)

# ============================== DATA ==============================
@st.cache_data(show_spinner="Loading clinical trial dataset...")
def load_data(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    data = pd.read_csv(path)
    # Normalize common text fields while preserving data otherwise
    if "treatment_group" in data.columns:
        data["treatment_group"] = data["treatment_group"].astype("string").str.strip()
    if "sex" in data.columns:
        data["sex"] = data["sex"].astype("string").str.strip()
    if "dropout" in data.columns:
        data["dropout"] = data["dropout"].map({True: 1, False: 0, "True": 1, "False": 0, "TRUE": 1, "FALSE": 0}).fillna(data["dropout"])
        data["dropout"] = pd.to_numeric(data["dropout"], errors="coerce").fillna(0).astype(int)
    numeric_cols = [c for c in data.columns if c in ["age", "baseline_score", "week4_score", "week8_score", "week12_score", "week12_change"]]
    for c in numeric_cols:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    return data

@st.cache_data(show_spinner=False)
def missing_report(data):
    n = len(data)
    counts = data.isna().sum()
    return pd.DataFrame({
        "Column": counts.index,
        "Missing Count": counts.values,
        "Missing Percentage (%)": (counts.values / n * 100).round(2) if n else 0
    }).sort_values("Missing Count", ascending=False)

@st.cache_data(show_spinner=False)
def csv_bytes(data):
    return data.to_csv(index=False).encode("utf-8")

# ============================== HELPERS ==============================
def safe_mean(series):
    return float(series.mean()) if series is not None and series.notna().any() else np.nan

def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"

def chart_style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=13, pad=12)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# ============================== LOAD + VALIDATE ==============================
df = load_data(str(DATA_PATH))
if df is None:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info("Place simulated_trial.csv inside the project's data folder.")
    st.stop()

required = ["patient_id", "treatment_group", "age", "sex", "baseline_score", "dropout"]
missing_required = [c for c in required if c not in df.columns]
if missing_required:
    st.error("Required columns missing: " + ", ".join(missing_required))
    st.stop()

score_cols = [c for c in ["baseline_score", "week4_score", "week8_score", "week12_score"] if c in df.columns]
groups = sorted(df["treatment_group"].dropna().unique().tolist())
drug_df = df[df["treatment_group"] == "Drug"]
placebo_df = df[df["treatment_group"] == "Placebo"]
total = len(df)
dropouts = int(df["dropout"].sum())
completed = total - dropouts
drop_rate = dropouts / total * 100 if total else 0

st.sidebar.markdown("### 🧬 Clinical Trial Analyzer")
page = st.sidebar.radio("Navigation", ["Dashboard Overview", "Participant Analysis", "Baseline Analysis", "Treatment Effect", "Clinical Trial Data"], index=0)
st.sidebar.divider()
st.sidebar.caption("Clinical Trial Analyzer v1.2")
st.sidebar.caption("Educational simulated dataset")
st.sidebar.caption("© 2026 Clinical Trial Analyzer")

st.markdown("""
<div class="hero-card">
  <h1>🧬 Clinical Trial Analyzer <span style="font-size:.85rem; opacity:.8;">v1.2</span></h1>
  <p>Clinical research dashboard · Drug vs Placebo · Simulated study data</p>
</div>
""", unsafe_allow_html=True)

# ============================== DASHBOARD ==============================
if page == "Dashboard Overview":
    st.header("📊 Dashboard Overview")
    a, b, c, d = st.columns(4)
    a.metric("Total Participants", f"{total:,}")
    b.metric("Completed Participants", f"{completed:,}")
    c.metric("Dropouts", f"{dropouts:,}")
    d.metric("Dropout Rate", f"{drop_rate:.1f}%")
    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("Participant Distribution")
        counts = df["treatment_group"].value_counts().reindex(groups, fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(counts.index.astype(str), counts.values)
        chart_style(ax, "Participants by Treatment Group", "Treatment Group", "Participants")
        for i, v in enumerate(counts.values): ax.text(i, v, str(v), ha="center", va="bottom")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with right:
        st.subheader("Dropout Rate Comparison")
        rate_values = []
        rate_labels = []
        for group in groups:
            g = df[df["treatment_group"] == group]
            rate_values.append((g["dropout"].sum() / len(g) * 100) if len(g) else 0)
            rate_labels.append(group)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(rate_labels, rate_values)
        chart_style(ax, "Dropout Rate by Group", "Treatment Group", "Dropout Rate (%)")
        for i, v in enumerate(rate_values): ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.subheader("Clinical Trial Score Progression")
    if len(score_cols) >= 2:
        # Explicitly order timepoints; prevents labels appearing out of sequence.
        period_names = {"baseline_score": "Baseline", "week4_score": "Week 4", "week8_score": "Week 8", "week12_score": "Week 12"}
        x_labels = [period_names[c] for c in score_cols]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for group in ["Drug", "Placebo"]:
            g = df[df["treatment_group"] == group]
            means = [safe_mean(g[c]) for c in score_cols]
            ax.plot(x_labels, means, marker="o", linewidth=2.5, markersize=6, label=group)
        chart_style(ax, "Mean Clinical Score Over Study Period", "Study Period", "Mean Score")
        ax.legend(frameon=False)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.warning("Score progression columns are incomplete in the dataset.")

    st.subheader("Missing Data Overview")
    total_missing = int(df.isna().sum().sum())
    st.metric("Total Missing Values", total_missing)
    report = missing_report(df)
    st.dataframe(report, width="stretch", hide_index=True)

# ============================== PARTICIPANT ANALYSIS ==============================
elif page == "Participant Analysis":
    st.header("👥 Participant Analysis")
    f1, f2 = st.columns(2)
    with f1:
        group_filter = st.selectbox("Treatment Group", ["All"] + groups, key="participant_group")
    sex_values = sorted(df["sex"].dropna().astype(str).unique().tolist())
    with f2:
        sex_filter = st.selectbox("Sex", ["All"] + sex_values, key="participant_sex")
    filtered = df.copy()
    if group_filter != "All": filtered = filtered[filtered["treatment_group"] == group_filter]
    if sex_filter != "All": filtered = filtered[filtered["sex"].astype(str) == sex_filter]
    st.metric("Filtered Participants", len(filtered))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Age Distribution")
        ages = filtered["age"].dropna()
        fig, ax = plt.subplots(figsize=(7, 4))
        if len(ages): ax.hist(ages, bins=15, edgecolor="white", alpha=.85)
        chart_style(ax, "Age Distribution", "Age (years)", "Participants")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with col2:
        st.subheader("Sex Distribution")
        sex_counts = filtered["sex"].value_counts(dropna=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        if len(sex_counts): ax.bar(sex_counts.index.astype(str), sex_counts.values)
        chart_style(ax, "Participants by Sex", "Sex", "Participants")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.subheader("Participants by Treatment Group and Sex")
    cross = pd.crosstab(filtered["treatment_group"], filtered["sex"], dropna=False)
    st.dataframe(cross, width="stretch")
    st.subheader("Participant Details")
    cols = [c for c in ["patient_id", "treatment_group", "age", "sex", "baseline_score", "dropout"] if c in filtered.columns]
    st.dataframe(filtered[cols], width="stretch", hide_index=True)
    st.download_button("Download Filtered Participants CSV", csv_bytes(filtered), "participant_analysis.csv", "text/csv")

# ============================== BASELINE ANALYSIS ==============================
elif page == "Baseline Analysis":
    st.header("⚖️ Baseline Analysis")
    baseline_cols = [c for c in ["age", "baseline_score"] if c in df.columns]
    summary = df.groupby("treatment_group")[baseline_cols].agg(["count", "mean", "std", "median"]).round(2)
    st.subheader("Baseline Summary Statistics")
    st.dataframe(summary, width="stretch")

    c1, c2 = st.columns(2)
    for col, container, label in [("baseline_score", c1, "Baseline Score"), ("age", c2, "Age")]:
        if col not in df.columns: continue
        with container:
            st.subheader(f"{label} by Treatment Group")
            fig, ax = plt.subplots(figsize=(7, 4))
            data_to_plot = [df.loc[df["treatment_group"] == g, col].dropna() for g in groups]
            ax.boxplot(data_to_plot, tick_labels=groups, showmeans=True)
            chart_style(ax, f"{label} Comparison", "Treatment Group", label)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

# ============================== TREATMENT EFFECT ==============================
elif page == "Treatment Effect":
    st.header("💊 Treatment Effect Analysis")
    if "week12_change" not in df.columns:
        st.warning("The week12_change column is not present in the dataset.")
        st.stop()
    drug_changes = drug_df["week12_change"].dropna()
    placebo_changes = placebo_df["week12_change"].dropna()
    drug_mean = safe_mean(drug_changes)
    placebo_mean = safe_mean(placebo_changes)
    difference = drug_mean - placebo_mean if pd.notna(drug_mean) and pd.notna(placebo_mean) else np.nan
    # v1.2 inferential statistics (educational demonstration only)
    drug_n, placebo_n = len(drug_changes), len(placebo_changes)
    drug_sd = float(drug_changes.std(ddof=1)) if drug_n > 1 else np.nan
    placebo_sd = float(placebo_changes.std(ddof=1)) if placebo_n > 1 else np.nan
    pooled_sd = np.sqrt(((drug_n - 1) * drug_sd**2 + (placebo_n - 1) * placebo_sd**2) / (drug_n + placebo_n - 2)) if drug_n > 1 and placebo_n > 1 else np.nan
    cohens_d = difference / pooled_sd if pd.notna(difference) and pd.notna(pooled_sd) and pooled_sd > 0 else np.nan
    se_difference = np.sqrt((drug_sd**2 / drug_n) + (placebo_sd**2 / placebo_n)) if drug_n > 0 and placebo_n > 0 and pd.notna(drug_sd) and pd.notna(placebo_sd) else np.nan
    welch_df = ((drug_sd**2 / drug_n + placebo_sd**2 / placebo_n)**2 /
                ((drug_sd**2 / drug_n)**2 / (drug_n - 1) + (placebo_sd**2 / placebo_n)**2 / (placebo_n - 1))) if drug_n > 1 and placebo_n > 1 and pd.notna(se_difference) and se_difference > 0 else np.nan
    if stats is not None and pd.notna(difference) and pd.notna(se_difference) and se_difference > 0 and pd.notna(welch_df):
        t_stat = difference / se_difference
        p_value = float(stats.ttest_ind(drug_changes, placebo_changes, equal_var=False, nan_policy="omit").pvalue)
        critical_t = float(stats.t.ppf(0.975, welch_df))
        ci_low, ci_high = difference - critical_t * se_difference, difference + critical_t * se_difference
    else:
        t_stat, p_value, ci_low, ci_high = np.nan, np.nan, np.nan, np.nan
    a, b, c = st.columns(3)
    a.metric("Drug Mean Change", fmt(drug_mean))
    b.metric("Placebo Mean Change", fmt(placebo_mean))
    c.metric("Mean Difference (Drug − Placebo)", fmt(difference))
    st.divider()

    st.subheader("Week 12 Change Comparison")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = [placebo_mean, drug_mean]
    ax.bar(["Placebo", "Drug"], values)
    ax.axhline(0, linestyle="--", linewidth=1)
    chart_style(ax, "Mean Week 12 Change from Baseline", "Treatment Group", "Mean Change")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader("Treatment Effect Statistics")
    stats_table = pd.DataFrame({"Metric": ["Drug Mean Change", "Placebo Mean Change", "Mean Difference (Drug − Placebo)", "Drug Participants with Change Data", "Placebo Participants with Change Data"],
                                "Value": [drug_mean, placebo_mean, difference, len(drug_changes), len(placebo_changes)]})
    st.dataframe(stats_table, width="stretch", hide_index=True)

    st.subheader("Statistical Inference (v1.2)")
    s1, s2, s3 = st.columns(3)
    s1.metric("Welch t-test p-value", fmt(p_value, 4))
    s2.metric("Cohen's d (effect size)", fmt(cohens_d, 3))
    s3.metric("95% CI for Mean Difference", f"{fmt(ci_low)} to {fmt(ci_high)}")
    inferential = pd.DataFrame({
        "Metric": ["Welch t-statistic", "Welch degrees of freedom", "P-value", "95% CI Lower", "95% CI Upper", "Cohen's d"],
        "Value": [t_stat, welch_df, p_value, ci_low, ci_high, cohens_d]
    })
    st.dataframe(inferential, width="stretch", hide_index=True)
    if pd.notna(p_value):
        if p_value < 0.05:
            st.success("The simulated group difference is statistically significant at the 0.05 level (p < 0.05).")
        else:
            st.info("The simulated group difference is not statistically significant at the 0.05 level (p ≥ 0.05).")
    else:
        st.warning("Statistical inference could not be calculated. Install SciPy and ensure both groups have enough non-missing observations.")
    st.info("This is simulated data for educational demonstration only. It is not real clinical evidence or medical advice.")

# ============================== CLINICAL TRIAL DATA ==============================
elif page == "Clinical Trial Data":
    st.header("📋 Clinical Trial Dataset")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{df.shape[0]:,}")
    b.metric("Columns", f"{df.shape[1]:,}")
    c.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
    st.divider()

    group_filter = st.selectbox("Filter Treatment Group", ["All"] + groups, key="data_group")
    filtered = df if group_filter == "All" else df[df["treatment_group"] == group_filter]
    st.subheader(f"Dataset ({len(filtered):,} rows)")
    st.dataframe(filtered, width="stretch", height=480)
    st.download_button("⬇️ Download Dataset CSV", csv_bytes(filtered), "clinical_trial_dataset.csv", "text/csv")

    st.subheader("Missing Data Report")
    st.dataframe(missing_report(df), width="stretch", hide_index=True)

# ============================== FOOTER ==============================
st.divider()
st.caption("Clinical Trial Analyzer v1.2 | Educational project | Simulated data only")

