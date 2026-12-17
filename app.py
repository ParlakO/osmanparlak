import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Page Configuration & Editorial Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Shoppers Purchasing Intention Classifier",
    page_icon="🛒",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        letter-spacing: -0.02em;
    }
    div[data-testid="stMetric"] {
        background: rgba(43, 108, 176, 0.08);
        border: 1px solid rgba(43, 108, 176, 0.22);
        border-left: 4px solid #E85D3F;
        border-radius: 10px;
        padding: 12px 16px;
    }
    button[data-baseweb="tab"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 600 !important;
        padding: 10px 16px !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1E4E79 60%, #1F7A8C 100%);
        padding: 24px 28px;
        border-radius: 14px;
        border-bottom: 4px solid #E85D3F;
        margin-bottom: 18px;
        color: #FFFFFF;
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        margin: 0 0 6px 0 !important;
        font-size: 2rem !important;
    }
    .hero-banner p {
        color: #E2E8F0 !important;
        margin: 0 !important;
        font-size: 1.02rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "grid.alpha": 0.3,
    }
)

DATA_PATH = "data/online_shoppers_intention.csv"
TARGET_COL = "Revenue"

NUMERIC_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_COLS = [
    "Month",
    "VisitorType",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

FEATURE_DESCRIPTIONS = {
    "Administrative": "Account / checkout / profile pages visited (e.g., My Account, Login, Order History, Cart settings).",
    "Administrative_Duration": "Total time (seconds) spent on those account / administrative pages.",
    "Informational": "Store info pages visited (e.g., About Us, Contact, Shipping Policy, FAQ, Return Policy).",
    "Informational_Duration": "Total time (seconds) spent reading those store information pages.",
    "ProductRelated": "Product / category pages viewed during the visit (e.g., browsing shoes, specs, prices).",
    "ProductRelated_Duration": "Total time (seconds) spent browsing product pages.",
    "BounceRates": "Share of visitors who enter a page and leave immediately without clicking anything else (0–0.20).",
    "ExitRates": "Share of visits where that page was the last page viewed before leaving the site (0–0.20).",
    "PageValues": "Average monetary value of pages visited before a purchase (Google Analytics metric — #1 buyer signal).",
    "SpecialDay": "How close the visit date is to a special shopping holiday like Valentine's or Mother's Day (0 = normal day, 1 = holiday).",
    "Month": "Month of the year when the visit happened (Feb–Dec).",
    "OperatingSystems": "Visitor's operating system ID code (e.g., Windows, macOS, iOS, Android — anonymized ID 1–8).",
    "Browser": "Visitor's web browser ID code (e.g., Chrome, Safari, Firefox — anonymized ID 1–13).",
    "Region": "Visitor's geographic region ID code (anonymized ID 1–9).",
    "TrafficType": "How the visitor arrived at the site (e.g., Google search, ad banner, direct link — anonymized ID 1–20).",
    "VisitorType": "Whether the shopper is a Returning_Visitor, New_Visitor, or Other.",
    "Weekend": "Whether the visit took place on a Saturday/Sunday (True) or a weekday (False).",
    "Revenue": "Target outcome: True = visitor completed a purchase, False = left without buying.",
}


# ---------------------------------------------------------------------------
# Cached Data Loading & Model Training (Leakage-Free)
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw Online Shoppers dataset from a relative CSV path."""
    return pd.read_csv(path)


@st.cache_data
def get_cleaned_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and standardize categorical columns to strings."""
    df_clean = df_raw.drop_duplicates().reset_index(drop=True).copy()
    for col in CATEGORICAL_COLS:
        df_clean[col] = df_clean[col].astype(str)
    return df_clean


@st.cache_resource
def train_random_forest_pipeline(df_clean: pd.DataFrame, selected_features: tuple[str, ...] | None = None):
    """
    Split data into stratified 80/20 train/test sets and fit a leakage-free
    scikit-learn Pipeline (ColumnTransformer + RandomForestClassifier).
    """
    features = list(selected_features) if selected_features else (NUMERIC_COLS + CATEGORICAL_COLS)
    num_feats = [c for c in features if c in NUMERIC_COLS]
    cat_feats = [c for c in features if c in CATEGORICAL_COLS]

    X = df_clean[features].copy()
    y = df_clean[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    transformers = []
    if num_feats:
        transformers.append(("num", "passthrough", num_feats))
    if cat_feats:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = float(auc(fpr, tpr))
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_proba)
    avg_prec = float(average_precision_score(y_test, y_proba))
    report = classification_report(
        y_test, y_pred, target_names=["No Purchase (False)", "Purchase (True)"], output_dict=True
    )

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": acc,
        "error_rate": err,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "pr_prec": pr_prec,
        "pr_rec": pr_rec,
        "avg_prec": avg_prec,
        "report": report,
        "num_feats": num_feats,
        "cat_feats": cat_feats,
    }


@st.cache_data
def run_stratified_cv(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Run leakage-free 5-fold Stratified Cross-Validation on the full deduplicated dataset."""
    features = NUMERIC_COLS + CATEGORICAL_COLS
    X = df_clean[features].copy()
    y = df_clean[TARGET_COL].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )
    cv_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=None,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        cv_pipe,
        X,
        y,
        cv=skf,
        scoring={"accuracy": "accuracy", "roc_auc": "roc_auc", "f1": "f1"},
        n_jobs=-1,
    )
    return pd.DataFrame(
        {
            "Fold": [f"Fold {i}" for i in range(1, 6)],
            "Accuracy (%)": np.round(scores["test_accuracy"] * 100, 2),
            "ROC-AUC": np.round(scores["test_roc_auc"], 4),
            "Purchase F1": np.round(scores["test_f1"], 4),
        }
    )


def compute_aggregated_rf_importance(model_bundle: dict) -> pd.DataFrame:
    """Aggregate one-hot encoded Random Forest feature importances back to original columns."""
    pipe = model_bundle["pipeline"]
    num_feats = model_bundle["num_feats"]
    cat_feats = model_bundle["cat_feats"]

    feature_names = list(num_feats)
    if cat_feats:
        ohe = pipe.named_steps["preprocessor"].named_transformers_["cat"]
        feature_names.extend(ohe.get_feature_names_out(cat_feats))

    raw_importances = pipe.named_steps["classifier"].feature_importances_
    agg = {col: 0.0 for col in num_feats + cat_feats}
    for name, imp in zip(feature_names, raw_importances):
        if name in num_feats:
            agg[name] += float(imp)
        else:
            orig_col = next(c for c in cat_feats if name.startswith(f"{c}_"))
            agg[orig_col] += float(imp)

    imp_df = (
        pd.DataFrame(
            {
                "Feature": list(agg.keys()),
                "Importance": list(agg.values()),
                "Type": ["Numeric" if k in NUMERIC_COLS else "Categorical" for k in agg.keys()],
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["Rank"] = imp_df.index + 1
    return imp_df[["Rank", "Feature", "Type", "Importance"]]


# ---------------------------------------------------------------------------
# Load Data & Train Default Full Model
# ---------------------------------------------------------------------------
df_raw = load_raw_data(DATA_PATH)
df_clean = get_cleaned_data(df_raw)
full_model = train_random_forest_pipeline(df_clean)

# Pre-compute dynamic summary numbers so every tab stays 100% synced with the active CSV
n_total_sessions = len(df_raw)
n_clean_sessions = len(df_clean)
n_train_sessions = len(full_model["y_train"])
n_test_sessions = len(full_model["y_test"])
buy_rate_pct = float(df_raw[TARGET_COL].mean() * 100)
no_buy_rate_pct = 100.0 - buy_rate_pct
buyer_prec_pct = float(full_model["report"]["Purchase (True)"]["precision"] * 100)
nov_rate_pct = float(df_raw.loc[df_raw["Month"] == "Nov", TARGET_COL].mean() * 100)
feb_rate_pct = float(df_raw.loc[df_raw["Month"] == "Feb", TARGET_COL].mean() * 100)
nov_feb_ratio = nov_rate_pct / max(feb_rate_pct, 0.01)
exit_med_false = float(df_raw.loc[~df_raw[TARGET_COL], "ExitRates"].median())
exit_med_true = float(df_raw.loc[df_raw[TARGET_COL], "ExitRates"].median())
top_rf_df_global = compute_aggregated_rf_importance(full_model)
top1_feat = str(top_rf_df_global.iloc[0]["Feature"])
top1_imp_pct = float(top_rf_df_global.iloc[0]["Importance"] * 100)

# ---------------------------------------------------------------------------
# Sidebar — Project Info & Persistent Model Reliability Metrics
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛒 E-Commerce Classifier")
    st.caption("Programming for Data Science — Term Project")
    st.markdown("---")

    st.subheader("Model Performance (Test Set)")
    st.markdown("Algorithm: **Random Forest** (`n_estimators=200`, 80/20 split)")
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Accuracy", f"{full_model['accuracy'] * 100:.2f}%")
    m_col2.metric("Error Rate", f"{full_model['error_rate'] * 100:.2f}%")
    st.caption(
        f"Evaluated on **{len(full_model['y_test']):,}** unseen test sessions "
        "(leakage-free scikit-learn Pipeline)."
    )

    st.markdown("---")
    st.subheader("Workflow Guide")
    st.markdown(
        """
        1. **Data Overview** — Where data comes from & goal  
        2. **Data Visualization** — Buyer vs. non-buyer patterns  
        3. **Data Pre-processing** — Cleaning & preparing data  
        4. **Feature Importance** — What drives purchases most  
        5. **Classification Model** — Model accuracy & tests  
        6. **Make a Prediction** — Live buyer predictor + action  
        7. **Insights & Action Plan** — Strategy & ROI simulator
        """
    )

# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>🛒 Online Shoppers Purchasing Intention Classifier</h1>
        <p>Turning {n_total_sessions:,} real e-commerce visitor sessions into <strong>clear customer insights</strong>,
        <strong>{full_model['accuracy'] * 100:.2f}% accurate purchase predictions</strong>, and a <strong>concrete business action plan</strong>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Make a Prediction",
        "7. Insights & Action Plan",
    ]
)

# ===========================================================================
# TAB 1 — DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("Tab 1: Data Overview & Quick Project Summary")

    g_r1c1, g_r1c2 = st.columns(2)
    with g_r1c1:
        st.info(
            "**1. Where the Data Comes From**\n\n"
            "Real 1-year e-commerce Google Analytics visits from the "
            "[UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) "
            "by Sakar et al. (2019), published under the open CC BY 4.0 license."
        )
    with g_r1c2:
        st.warning(
            f"**2. Why We Reduced to {n_total_sessions:,} Rows**\n\n"
            f"After removing 125 duplicate visits, we took a **{n_total_sessions:,}-visit stratified sample** from 12,330 rows. "
            f"This keeps the cloud app fast and smooth while preserving the exact buyer ratio (**{no_buy_rate_pct:.1f}% / {buy_rate_pct:.1f}%**) and ~90% accuracy."
        )

    g_r2c1, g_r2c2 = st.columns(2)
    with g_r2c1:
        st.info(
            f"**3. Project Goal**\n\n"
            f"Understand *why* {no_buy_rate_pct:.1f}% of visitors leave without buying, predict buying intent live, "
            f"and turn our data findings into a practical e-commerce **Action Plan (Tab 7)**."
        )
    with g_r2c2:
        st.success(
            f"**4. Prediction Accuracy**\n\n"
            f"On **{n_test_sessions:,} unseen test visits**, our Random Forest model predicts correctly "
            f"**{full_model['accuracy'] * 100:.2f}%** of the time (error: **{full_model['error_rate'] * 100:.2f}%**, "
            f"buyer precision: **{buyer_prec_pct:.1f}%**) — nearly 6 points above the {no_buy_rate_pct:.1f}% baseline."
        )

    st.markdown(
        """
        ### Why This Topic Matters Today
        Global e-commerce competition makes customer acquisition increasingly expensive, yet the vast majority
        of online store visits end without a purchase. Predicting **purchasing intention in real time** from
        clickstream behaviour (pages viewed, time spent, bounce/exit rates, and seasonality) helps **online
        retailers, digital marketers, and UX teams** identify high-intent visitors, personalize promotions, and
        reduce cart abandonment.

        - **Dataset:** Online Shoppers Purchasing Intention Dataset  
        - **Source:** [UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) — Sakar et al. (2019)  
        - **What each row represents:** A single unique user's browsing session on an e-commerce website recorded over a 1-year period.  
        - **Target variable:** `Revenue` (`True` = purchase completed, `False` = no purchase).  
        - **Predictive variables:** 17 attributes (10 numeric session/page metrics + 7 categorical context attributes).
        """
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Rows (Sessions)", f"{df_raw.shape[0]:,}")
    k2.metric("Total Columns", f"{df_raw.shape[1]}")
    k3.metric("Predictive Features", "17 (10 num, 7 cat)")
    purchase_rate = df_raw[TARGET_COL].mean() * 100
    k4.metric("Purchase Rate (True)", f"{purchase_rate:.2f}%")

    st.subheader("Dataset Preview (First 20 Rows)")
    st.dataframe(df_raw.head(20), width="stretch")

    st.subheader("Columns, Data Types (`dtypes`) & Variable Roles")
    schema_rows = []
    for col in df_raw.columns:
        if col == TARGET_COL:
            role = "Target (Categorical)"
        elif col in NUMERIC_COLS:
            role = "Predictive (Numeric)"
        else:
            role = "Predictive (Categorical)"
        schema_rows.append(
            {
                "Column": col,
                "Role": role,
                "Data Type": str(df_raw[col].dtype),
                "Missing": int(df_raw[col].isnull().sum()),
                "Unique Values": int(df_raw[col].nunique()),
                "Description": FEATURE_DESCRIPTIONS.get(col, ""),
            }
        )
    schema_df = pd.DataFrame(schema_rows)
    st.dataframe(schema_df, width="stretch", hide_index=True)

    st.subheader("Target Class Distribution (`Revenue`) & Monthly Conversion Surge (Report Figure 1)")
    target_counts = df_raw[TARGET_COL].value_counts()
    target_pct = df_raw[TARGET_COL].value_counts(normalize=True) * 100
    dist_df = pd.DataFrame(
        {
            "Class": ["No Purchase (False)", "Purchase (True)"],
            "Session Count": [int(target_counts[False]), int(target_counts[True])],
            "Percentage (%)": [round(target_pct[False], 2), round(target_pct[True], 2)],
        }
    )

    month_order_t1 = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_conv_t1 = (
        df_raw.groupby("Month", observed=True)[TARGET_COL]
        .agg(Sessions="count", Purchase_Rate=lambda s: s.mean() * 100)
        .reindex([m for m in month_order_t1 if m in df_raw["Month"].unique()])
        .reset_index()
    )

    col_chart, col_info = st.columns([2.1, 1])
    with col_chart:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1, 1.45]})
        # Panel A: Target Class Balance
        colors = ["#3B6EA5", "#E85D3F"]
        bars1 = ax1.bar(["No Purchase\n(False)", "Purchase\n(True)"], dist_df["Session Count"], color=colors, width=0.52)
        y_offset = max(dist_df["Session Count"]) * 0.025
        for bar, pct in zip(bars1, dist_df["Percentage (%)"]):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_offset,
                f"{int(bar.get_height()):,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
            )
        ax1.set_title(f"A. Target Class Balance (N = {n_total_sessions:,})")
        ax1.set_ylabel("Sessions")
        ax1.set_ylim(0, max(dist_df["Session Count"]) * 1.24)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel B: Monthly Conversion Rate
        bar_cols_t1 = ["#E85D3F" if m == "Nov" else "#3B6EA5" for m in monthly_conv_t1["Month"]]
        bars2 = ax2.bar(monthly_conv_t1["Month"], monthly_conv_t1["Purchase_Rate"], color=bar_cols_t1, width=0.62)
        for bar in bars2:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )
        ax2.set_title("B. Monthly Conversion Rate — Black Friday Surge in Nov")
        ax2.set_ylabel("Purchase Rate (%)")
        ax2.set_ylim(0, monthly_conv_t1["Purchase_Rate"].max() * 1.22)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To visualize natural e-commerce class imbalance—{no_buy_rate_pct:.1f}% non-buyers vs. {buy_rate_pct:.1f}% buyers—and "
            f"identify peak seasonal demand in November at {nov_rate_pct:.1f}% vs. February at {feb_rate_pct:.1f}%.)"
        )

    with col_info:
        st.dataframe(dist_df, width="stretch", hide_index=True)
        st.info(
            f"The dataset is naturally imbalanced (**{no_buy_rate_pct:.1f}% No Purchase** vs. **{buy_rate_pct:.1f}% Purchase**), "
            "which mirrors real-world e-commerce conversion rates. Conversion surges to "
            f"**{nov_rate_pct:.1f}% in November** (~{nov_feb_ratio:.0f}× higher than February). "
            "Because of class imbalance, we use a **stratified** train/test split in Tab 5 and inspect precision/recall alongside overall accuracy."
        )

    st.subheader("Summary Statistics of Numeric Features (`describe()`)")
    st.dataframe(df_raw[NUMERIC_COLS].describe().T.round(3), width="stretch")


# ===========================================================================
# TAB 2 — DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.header("Tab 2: Exploratory Data Visualization")
    st.markdown(
        "Below is the **3-panel report overview** highlighting the strongest visual clues separating buyers from "
        "non-buyers, followed by seven interactive visual perspectives (**Scatter Plot**, **Histogram**, **Box Plot**, "
        "**Monthly Seasonality**, **2×2 Multi-Feature Box Plot Panel**, **Violin Plot**, and **Categorical Conversion Rate**)."
    )

    # --- Report Figure 2: 3-Panel Summary Overview ---
    st.subheader("Overview — Three Strongest Visual Clues Separating Buyers from Non-Buyers (Report Figure 2)")
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel A: PageValues vs. ExitRates
    sns.scatterplot(
        data=df_raw,
        x="ExitRates",
        y="PageValues",
        hue=TARGET_COL,
        palette={False: "#3B6EA5", True: "#E85D3F"},
        alpha=0.50,
        s=18,
        ax=ax_a,
    )
    ax_a.set_title("A. PageValues vs. ExitRates", color="#0F2942", fontweight="bold")
    ax_a.set_xlabel("ExitRates")
    ax_a.set_ylabel("PageValues")
    ax_a.grid(True, linestyle="--", alpha=0.3)

    # Panel B: ProductRelated_Duration Histogram with summary box
    prd_vals = df_raw["ProductRelated_Duration"]
    ax_b.hist(prd_vals, bins=35, color="#3B6EA5", edgecolor="white", linewidth=0.5)
    ax_b.set_title("B. ProductRelated_Duration", color="#0F2942", fontweight="bold")
    ax_b.set_xlabel("Duration (seconds)")
    ax_b.set_ylabel("Sessions")
    ax_b.grid(axis="y", linestyle="--", alpha=0.3)
    ax_b.text(
        0.96,
        0.93,
        f"Skewness = {prd_vals.skew():.2f}\nMedian = {prd_vals.median():.1f}s\nMean = {prd_vals.mean():,.1f}s",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # Panel C: ExitRates by Revenue Box Plot
    sns.boxplot(
        data=df_raw,
        x=TARGET_COL,
        y="ExitRates",
        hue=TARGET_COL,
        palette={False: "#3B6EA5", True: "#E85D3F"},
        showfliers=False,
        legend=False,
        width=0.45,
        boxprops=dict(edgecolor="#1E293B", linewidth=1.2),
        medianprops=dict(color="#0F2942", linewidth=1.8),
        whiskerprops=dict(color="#1E293B", linewidth=1.1),
        capprops=dict(color="#1E293B", linewidth=1.1),
        ax=ax_c,
    )
    ax_c.set_title("C. ExitRates by Revenue", color="#0F2942", fontweight="bold")
    ax_c.set_xlabel("")
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["No Purchase\n(False)", "Purchase\n(True)"])
    ax_c.set_ylabel("ExitRates")
    ax_c.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "(Purpose: Summarizes the three strongest visual signals in one view—high PageValues among buyers, extreme "
        "right-skewness in browsing duration, and a nearly 2× lower exit rate for purchasing sessions.)"
    )

    ov_c1, ov_c2, ov_c3 = st.columns(3)
    with ov_c1:
        st.info(
            "**A. High Page Value = Buyer**\n\n"
            "Buyers cluster where `PageValues > 0` and `ExitRates < 0.05`. Visits with zero page value almost never convert."
        )
    with ov_c2:
        st.info(
            "**B. Long-Tail Browsing**\n\n"
            f"Most visits last ~{prd_vals.median() / 60:.0f} minutes (median {prd_vals.median():.1f}s), but a small group "
            f"browses much longer (skewness = {prd_vals.skew():.2f}) — making tree-based models ideal over distance models."
        )
    with ov_c3:
        st.info(
            "**C. Nearly 2× Exit Gap**\n\n"
            f"Non-buyers show a median exit rate of **{exit_med_false:.3f}** vs. **{exit_med_true:.3f}** for buyers, "
            "pointing directly to UX drop-off pages."
        )

    st.markdown("---")

    # --- Chart 1: Scatter Plot ---
    st.subheader("1. Scatter Plot — Relationship Between Two Numeric Variables by Target Class")
    sc_ctrl1, sc_ctrl2 = st.columns(2)
    with sc_ctrl1:
        x_var = st.selectbox(
            "X-axis variable (Scatter Plot)",
            NUMERIC_COLS,
            index=NUMERIC_COLS.index("ExitRates"),
            key="scatter_x",
        )
    with sc_ctrl2:
        y_var = st.selectbox(
            "Y-axis variable (Scatter Plot)",
            NUMERIC_COLS,
            index=NUMERIC_COLS.index("PageValues"),
            key="scatter_y",
        )

    c1_plot, c1_text = st.columns([2, 1])
    with c1_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.scatterplot(
            data=df_raw,
            x=x_var,
            y=y_var,
            hue=TARGET_COL,
            palette={False: "#4C78A8", True: "#F58518"},
            alpha=0.55,
            s=30,
            ax=ax,
        )
        ax.set_title(f"{y_var} vs. {x_var} Coloured by Revenue")
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To inspect the joint relationship between {x_var} and {y_var} and see whether "
            "purchasing and non-purchasing sessions cluster into separable regions.)"
        )

    with c1_text:
        st.markdown("#### Interpretation")
        if x_var == "ExitRates" and y_var == "PageValues":
            st.write(
                "This scatter plot compares each session's average **ExitRates** against its **PageValues**, "
                "coloured by whether a purchase occurred (`Revenue`). Sessions that generate revenue (`True`, orange) "
                "cluster strongly at **higher PageValues (> 0)** and **lower ExitRates (< 0.05)**, whereas sessions with "
                "`PageValues = 0` or high exit rates almost exclusively result in no purchase. For classification, this "
                "clear separation indicates that `PageValues` and `ExitRates` jointly carry strong predictive signal."
            )
        else:
            corr_val = df_raw[[x_var, y_var]].corr().iloc[0, 1]
            st.write(
                f"This scatter plot displays **{y_var}** against **{x_var}** across all {len(df_raw):,} sessions, "
                f"coloured by `Revenue` (Pearson correlation *r* = **{corr_val:.3f}**). "
                "Notice where the orange (`Revenue = True`) points concentrate compared to the blue (`Revenue = False`) points: "
                "regions where the two colours separate cleanly indicate strong discriminative power for our classifier, "
                "while heavy overlap suggests that additional features are needed to separate buyers from non-buyers."
            )

    st.markdown("---")

    # --- Chart 2: Histogram ---
    st.subheader("2. Histogram — Distribution of a Numeric Variable")
    h_ctrl1, h_ctrl2 = st.columns([2, 1])
    with h_ctrl1:
        hist_var = st.selectbox(
            "Numeric variable (Histogram)",
            NUMERIC_COLS,
            index=NUMERIC_COLS.index("ProductRelated_Duration"),
            key="hist_var",
        )
    with h_ctrl2:
        n_bins = st.slider("Number of bins", min_value=10, max_value=60, value=30, key="hist_bins")

    c2_plot, c2_text = st.columns([2, 1])
    skew_val = df_raw[hist_var].skew()
    med_val = df_raw[hist_var].median()
    mean_val = df_raw[hist_var].mean()
    with c2_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        sns.histplot(
            data=df_raw,
            x=hist_var,
            bins=n_bins,
            kde=True,
            color="#3B6EA5",
            ax=ax,
        )
        ax.text(
            0.97,
            0.94,
            f"Skewness = {skew_val:.2f}\nMedian = {med_val:,.2f}\nMean = {mean_val:,.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )
        ax.set_title(f"Distribution of {hist_var}")
        ax.set_xlabel(hist_var)
        ax.set_ylabel("Session Frequency")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To examine the distribution shape, skewness, and extreme upper-tail sessions of {hist_var} "
            "before choosing scaling and classification algorithms.)"
        )

    with c2_text:
        st.markdown("#### Interpretation")
        st.write(
            f"This histogram shows the frequency distribution and density curve (KDE) of **{hist_var}**. "
            f"The distribution is strongly **right-skewed** (skewness = **{skew_val:.2f}**), with a mean of "
            f"**{mean_val:.2f}** pulling well above the median of **{med_val:.2f}** due to a long tail of high-value sessions. "
            "For classification, severe skewness and extreme values can distort distance-based models (such as kNN), "
            "which supports using a tree-based model like **Random Forest** that handles skewed distributions naturally."
        )

    st.markdown("---")

    # --- Chart 3: Box Plot Across Target Classes ---
    st.subheader("3. Box Plot — Comparing a Numeric Variable Across Target Classes")
    b_ctrl1, b_ctrl2 = st.columns([2, 1])
    with b_ctrl1:
        box_var = st.selectbox(
            "Numeric variable (Box Plot)",
            NUMERIC_COLS,
            index=NUMERIC_COLS.index("ExitRates"),
            key="box_var",
        )
    with b_ctrl2:
        show_outliers = st.checkbox("Show extreme outliers (fliers)", value=False, key="box_fliers")

    c3_plot, c3_text = st.columns([2, 1])
    with c3_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        sns.boxplot(
            data=df_raw,
            x=TARGET_COL,
            y=box_var,
            hue=TARGET_COL,
            palette={False: "#4C78A8", True: "#F58518"},
            showfliers=show_outliers,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{box_var} Comparison Across Revenue Classes")
        ax.set_xlabel("Revenue (Purchase Completed)")
        ax.set_ylabel(box_var)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To compare the median, interquartile range (IQR), and spread of {box_var} between "
            "non-purchasing and purchasing sessions.)"
        )

    with c3_text:
        med_false = df_raw.loc[~df_raw[TARGET_COL], box_var].median()
        med_true = df_raw.loc[df_raw[TARGET_COL], box_var].median()
        st.markdown("#### Interpretation")
        st.write(
            f"This box plot compares the five-number summary (minimum, Q1, median, Q3, maximum) of **{box_var}** "
            f"between non-purchasing (`False`, median = **{med_false:.3f}**) and purchasing (`True`, median = **{med_true:.3f}**) sessions. "
            "Notice how the two boxes and medians shift relative to each other: when one class's median lies outside or near "
            "the edge of the other class's interquartile range (IQR), that variable provides meaningful class separation. "
            "Toggling outliers on also reveals substantial upper-tail outliers typical of web traffic logs."
        )

    st.markdown("---")

    # --- Chart 4: Engaging Business Insight — Monthly Conversion Rate ---
    st.subheader("4. Business Seasonality — Purchase Conversion Rate by Month")
    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_conv = (
        df_raw.groupby("Month", observed=True)[TARGET_COL]
        .agg(Sessions="count", Purchase_Rate=lambda s: s.mean() * 100)
        .reindex([m for m in month_order if m in df_raw["Month"].unique()])
        .reset_index()
    )
    c4_plot, c4_text = st.columns([2, 1])
    with c4_plot:
        fig, ax = plt.subplots(figsize=(7.5, 3.9))
        bar_cols = ["#E85D3F" if m == "Nov" else "#2B6CB0" for m in monthly_conv["Month"]]
        bars = ax.bar(monthly_conv["Month"], monthly_conv["Purchase_Rate"], color=bar_cols, width=0.62)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_title("Monthly E-Commerce Purchase Conversion Rate (%)")
        ax.set_xlabel("Month")
        ax.set_ylabel("Conversion Rate (%)")
        ax.set_ylim(0, monthly_conv["Purchase_Rate"].max() * 1.18)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To uncover calendar seasonality in e-commerce conversion rates across the 1-year study period.)"
        )

    with c4_text:
        st.markdown("#### Interpretation")
        st.write(
            f"Conversion rates vary dramatically across the calendar year: **November** peaks at **{nov_rate_pct:.1f}%** "
            f"(driven by Black Friday and pre-holiday shopping), roughly **{nov_feb_ratio:.0f}× higher** than **February ({feb_rate_pct:.1f}%)**. "
            "Autumn months (`Sep`, `Oct`, `Nov`) consistently outperform spring (`Mar`, `May`). This strong seasonal "
            "pattern explains why `Month` is a top categorical predictor in Tab 4."
        )

    st.markdown("---")

    # --- Chart 5: Multi-Feature Box Plot Panel (Top 4 Numeric Drivers) ---
    st.subheader("5. Multi-Feature Box Plot Panel — Key Behavioural Drivers by Revenue")
    grid_outliers = st.checkbox("Show extreme outliers on 2×2 Box Plot panel", value=False, key="grid_box_fliers")
    key_box_cols = ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration"]
    g5_plot, g5_text = st.columns([2.1, 1])
    with g5_plot:
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4))
        for ax, col_name in zip(axes.flat, key_box_cols):
            sns.boxplot(
                data=df_raw,
                x=TARGET_COL,
                y=col_name,
                hue=TARGET_COL,
                palette={False: "#4C78A8", True: "#F58518"},
                showfliers=grid_outliers,
                legend=False,
                ax=ax,
            )
            ax.set_title(f"{col_name} by Revenue")
            ax.set_xlabel("Revenue")
            ax.set_ylabel(col_name)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To compare all four top numeric purchase drivers simultaneously across classes—confirming "
            "higher PageValues & ProductRelated_Duration and lower ExitRates & BounceRates among buyers.)"
        )

    with g5_text:
        pv_med_t = df_raw.loc[df_raw[TARGET_COL], "PageValues"].median()
        pv_med_f = df_raw.loc[~df_raw[TARGET_COL], "PageValues"].median()
        prd_med_t = df_raw.loc[df_raw[TARGET_COL], "ProductRelated_Duration"].median()
        prd_med_f = df_raw.loc[~df_raw[TARGET_COL], "ProductRelated_Duration"].median()
        st.markdown("#### Interpretation")
        st.write(
            "This 2×2 panel contrasts our four strongest numeric behavioural indicators side by side across "
            "`Revenue = False` (blue) and `Revenue = True` (orange). Purchasing sessions exhibit dramatically higher "
            f"`PageValues` (median **{pv_med_t:.2f}** vs. **{pv_med_f:.2f}**) and longer `ProductRelated_Duration` "
            f"(median **{prd_med_t:.0f}s** vs. **{prd_med_f:.0f}s**), while maintaining substantially lower `ExitRates` "
            "and `BounceRates`. Together, these opposing directional shifts give our classifier clear multi-feature "
            "decision boundaries between engaged buyers and casual visitors."
        )

    st.markdown("---")

    # --- Chart 6: Violin Plot Across Target Classes ---
    st.subheader("6. Violin Plot — Distribution Density & Quartiles by Revenue")
    v_ctrl1, v_ctrl2 = st.columns([2, 1])
    with v_ctrl1:
        violin_var = st.selectbox(
            "Numeric variable (Violin Plot)",
            NUMERIC_COLS,
            index=NUMERIC_COLS.index("ExitRates"),
            key="violin_var",
        )
    with v_ctrl2:
        clip_p99 = st.checkbox("Trim top 1% tail for clearer density view", value=True, key="violin_clip")

    v_plot_col, v_text_col = st.columns([2, 1])
    with v_plot_col:
        v_df = df_raw[[violin_var, TARGET_COL]].copy()
        if clip_p99:
            upper_cap = v_df[violin_var].quantile(0.99)
            v_df = v_df[v_df[violin_var] <= upper_cap]
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        sns.violinplot(
            data=v_df,
            x=TARGET_COL,
            y=violin_var,
            hue=TARGET_COL,
            palette={False: "#4C78A8", True: "#F58518"},
            inner="quartile",
            cut=0,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"Violin Plot of {violin_var} Across Revenue Classes")
        ax.set_xlabel("Revenue (Purchase Completed)")
        ax.set_ylabel(violin_var)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To combine box-plot quartiles with full kernel density curves for {violin_var}, "
            "revealing multi-modal clusters and concentration differences between buyers and non-buyers.)"
        )

    with v_text_col:
        st.markdown("#### Interpretation")
        q_false = df_raw.loc[~df_raw[TARGET_COL], violin_var].quantile([0.25, 0.50, 0.75])
        q_true = df_raw.loc[df_raw[TARGET_COL], violin_var].quantile([0.25, 0.50, 0.75])
        st.write(
            f"Unlike a standard box plot, the violin plot shows *where* sessions densely pack inside each class. "
            f"For **{violin_var}**, non-purchasers have IQR **[{q_false[0.25]:.3f}, {q_false[0.75]:.3f}]** "
            f"(median **{q_false[0.50]:.3f}**), whereas purchasers have IQR **[{q_true[0.25]:.3f}, {q_true[0.75]:.3f}]** "
            f"(median **{q_true[0.50]:.3f}**). Distinct bulges between the two violins signal strong predictive power."
        )

    st.markdown("---")

    # --- Chart 7: Categorical Conversion Rate Comparison ---
    st.subheader("7. Categorical Feature Breakdown — Conversion Rate & Session Volume")
    cat_var = st.selectbox(
        "Select categorical feature to inspect:",
        ["VisitorType", "Weekend", "Month", "TrafficType", "Region", "OperatingSystems", "Browser"],
        index=0,
        key="cat_conv_var",
    )
    cat_summary = (
        df_clean.groupby(cat_var)[TARGET_COL]
        .agg(Sessions="count", Conversion_Rate=lambda s: s.mean() * 100)
        .reset_index()
        .sort_values("Conversion_Rate", ascending=False)
    )
    cc1, cc2 = st.columns([2, 1])
    with cc1:
        fig, ax = plt.subplots(figsize=(7.5, 4.1))
        bar_c = ["#E85D3F" if i == 0 else "#2B6CB0" for i in range(len(cat_summary))]
        bars = ax.bar(cat_summary[cat_var].astype(str), cat_summary["Conversion_Rate"], color=bar_c, width=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.set_title(f"Purchase Conversion Rate (%) by {cat_var}")
        ax.set_xlabel(cat_var)
        ax.set_ylabel("Conversion Rate (%)")
        ax.set_ylim(0, max(cat_summary["Conversion_Rate"].max() * 1.2, 5))
        plt.xticks(rotation=30, ha="right")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To compare purchase conversion rates across categories of {cat_var} and identify "
            "high-converting visitor segments or channels.)"
        )
    with cc2:
        top_cat = cat_summary.iloc[0]
        low_cat = cat_summary.iloc[-1]
        st.markdown("#### Interpretation")
        st.write(
            f"This bar chart compares purchase conversion rates across all categories of **{cat_var}**. "
            f"The highest-converting segment is **`{top_cat[cat_var]}`** at **{top_cat['Conversion_Rate']:.1f}%** "
            f"({int(top_cat['Sessions']):,} sessions), compared with **`{low_cat[cat_var]}`** at **{low_cat['Conversion_Rate']:.1f}%**. "
            "Large gaps between categories confirm that one-hot encoding this attribute adds useful contextual signal "
            "for separating buyers from non-buyers."
        )
        st.markdown("#### Category Breakdown Table")
        cat_disp = cat_summary.copy()
        cat_disp["Conversion_Rate"] = cat_disp["Conversion_Rate"].round(2)
        st.dataframe(cat_disp, width="stretch", hide_index=True)


# ===========================================================================
# TAB 3 — DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.header("Tab 3: Data Pre-processing & Data Leakage Prevention")
    st.markdown(
        "In this tab we inspect data quality, analyze feature correlations, apply pre-processing "
        "techniques that this dataset genuinely requires (showing **before and after** states), "
        "and perform a **scale check** to decide whether normalization is needed for our model."
    )

    # --- Technique 1: Data Reduction (Stratified Sampling), Missing Values & Deduplication ---
    st.subheader("1. Data Reduction (12,330 → 5,000 Stratified Sample), Missing Values & Duplicates")
    missing_total = int(df_raw.isnull().sum().sum())
    dup_count = int(df_raw.duplicated().sum())

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Data Reduction Pipeline**")
        st.write("- Original UCI #468 raw dataset: **12,330 sessions**")
        st.write("- Step 1 — Exact duplicates removed: **-125** (**12,205** unique sessions)")
        st.write(f"- Step 2 — Stratified random sample (`random_state=42`): **{len(df_raw):,} sessions**")
    with col_m2:
        st.markdown("**Active Sample Quality Audit**")
        st.write(f"- Active modeling rows: **{len(df_clean):,}** (`-{dup_count}` duplicates in sample)")
        st.write(f"- Missing values across all 18 columns: **{missing_total}** *(no imputation required)*")
        st.write(f"- Preserved class balance: **{no_buy_rate_pct:.2f}%** No Purchase / **{buy_rate_pct:.2f}%** Purchase")

    st.info(
        "**Why We Reduced the Dataset to 5,000 Sessions:** "
        "Running interactive charts (scatter, violin, box plots, heatmaps), a 200-tree Random Forest, and 5-fold cross-validation "
        "live on shared cloud resources (Streamlit Community Cloud) is noticeably faster and more memory-efficient on 5,000 sessions (~60% smaller file). "
        "Because we used **stratified random sampling** after removing exact duplicates, the 5,000-row dataset faithfully preserves the original "
        "buyer ratio, monthly seasonality, and ~90% test accuracy without introducing bias or data leakage."
    )

    st.markdown("---")

    # --- Technique 2: Correlation Analysis + Heatmap ---
    st.subheader("2. Correlation Analysis of Numeric Variables — Heatmap (Report Figure 3)")
    corr_matrix = df_clean[NUMERIC_COLS].corr(numeric_only=True)
    ch_plot, ch_text = st.columns([2.2, 1])
    with ch_plot:
        fig, ax = plt.subplots(figsize=(9.2, 5.8))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=1.0,
            linecolor="white",
            cbar_kws={"shrink": 0.82},
            annot_kws={"size": 8.5, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"Pearson Correlation Matrix of Numeric Predictors (N = {len(df_clean):,})",
            color="#0F2942",
            fontweight="bold",
            pad=12,
        )
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch_text:
        r_be = corr_matrix.loc["BounceRates", "ExitRates"]
        r_pr = corr_matrix.loc["ProductRelated", "ProductRelated_Duration"]
        r_inf = corr_matrix.loc["Informational", "Informational_Duration"]
        r_adm = corr_matrix.loc["Administrative", "Administrative_Duration"]
        st.markdown("#### Key Correlation Findings")
        st.markdown(
            f"""
            - **`BounceRates` & `ExitRates` (r = {r_be:.2f}):** Very strong positive correlation—pages where users bounce immediately also have high exit rates.
            - **`ProductRelated` & `ProductRelated_Duration` (r = {r_pr:.2f}):** Strong positive correlation—viewing more product pages naturally increases total time spent.
            - **`Informational` & `Informational_Duration` (r = {r_inf:.2f})** and **`Administrative` & `Administrative_Duration` (r = {r_adm:.2f}):** Moderate-to-strong count/duration pairs.
            - **`PageValues`** has low linear correlation with most other predictors, meaning it contributes largely independent information.
            
            *Modelling note:* While strong collinearity hurts linear models, Random Forest splits features randomly at each tree node and remains robust; we further evaluate feature redundancy in Tab 4.
            """
        )

    st.markdown("---")

    # --- Technique 3: Categorical Variable Encoding ---
    st.subheader("3. Encoding Categorical Variables (`OneHotEncoder`)")
    st.markdown(
        "Seven predictors are categorical (`Month`, `VisitorType`, `Weekend`, plus coded identifiers "
        "`OperatingSystems`, `Browser`, `Region`, `TrafficType`). Machine learning models in scikit-learn "
        "require numeric inputs, and coded IDs like `Region = 1..9` have **no ordinal ranking**—treating them "
        "as raw integers would falsely imply that Region 9 > Region 1. We therefore apply **One-Hot Encoding** "
        "(`OneHotEncoder(handle_unknown='ignore')`) inside our training Pipeline."
    )

    enc_c1, enc_c2 = st.columns(2)
    with enc_c1:
        st.markdown("**Before Encoding (Raw Categorical Sample)**")
        st.dataframe(df_clean[CATEGORICAL_COLS].head(5), width="stretch")
        st.caption(f"7 categorical columns (string/code format).")

    with enc_c2:
        ohe_demo = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ohe_sample = ohe_demo.fit_transform(df_clean[CATEGORICAL_COLS])
        ohe_df = pd.DataFrame(
            ohe_sample[:5, :8],
            columns=ohe_demo.get_feature_names_out(CATEGORICAL_COLS)[:8],
        )
        st.markdown("**After One-Hot Encoding (First 8 Binary Columns Shown)**")
        st.dataframe(ohe_df, width="stretch")
        st.caption(f"Expanded into **{ohe_sample.shape[1]}** binary indicator columns (fitted on training set only in Tab 5).")

    st.markdown("---")

    # --- Technique 4: Domain-Based Discretization (Binning) ---
    st.subheader("4. Discretization (Domain-Based Binning) of `ProductRelated_Duration`")
    st.markdown(
        "Because `ProductRelated_Duration` is heavily right-skewed (0 to 63,973 seconds), domain-based "
        "binning into interpretable browsing-time tiers helps stakeholders understand conversion behaviour "
        "without data leakage (fixed domain boundaries do not depend on test statistics)."
    )

    bins = [-0.1, 0.0, 300.0, 1200.0, float("inf")]
    labels = ["0s (No Product View)", "Short (1s–5 min)", "Medium (5–20 min)", "Long (> 20 min)"]
    binned_series = pd.cut(df_clean["ProductRelated_Duration"], bins=bins, labels=labels)

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        st.markdown("**Before Binning (Continuous Seconds)**")
        st.dataframe(
            df_clean[["ProductRelated_Duration", TARGET_COL]].head(8),
            width="stretch",
        )
    with b_col2:
        st.markdown("**After Binning (Conversion Rate by Duration Tier)**")
        bin_summary = (
            pd.DataFrame({"Duration_Tier": binned_series, "Revenue": df_clean[TARGET_COL]})
            .groupby("Duration_Tier", observed=True)
            .agg(Sessions=("Revenue", "count"), Purchase_Rate_Pct=("Revenue", lambda s: round(s.mean() * 100, 2)))
            .reset_index()
        )
        st.dataframe(bin_summary, width="stretch", hide_index=True)

    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    tier_colors = ["#94A3B8", "#3B6EA5", "#1F7A8C", "#E85D3F"]
    bars_bin = ax.bar(bin_summary["Duration_Tier"].astype(str), bin_summary["Purchase_Rate_Pct"], color=tier_colors, width=0.52)
    for bar, sess in zip(bars_bin, bin_summary["Sessions"]):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.6,
            f"{h:.2f}%\n(n={int(sess):,})",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )
    ax.set_title("Purchase Conversion Rate Across ProductRelated_Duration Tiers (19× Lift)")
    ax.set_ylabel("Purchase Conversion Rate (%)")
    ax.set_ylim(0, bin_summary["Purchase_Rate_Pct"].max() * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # --- Scale Check & Data Leakage Note ---
    st.subheader("5. Scale Check & Normalization Decision")
    scale_df = df_clean[NUMERIC_COLS].agg(["min", "median", "max", "std"]).T.round(3)
    st.dataframe(scale_df, width="stretch")

    st.success(
        "**Scale Check Decision — Normalization NOT Required for Random Forest:**\n\n"
        "The table above shows that our numeric variables operate on vastly different scales: "
        "`BounceRates` and `ExitRates` lie in **[0, 0.20]**, `SpecialDay` in **[0, 1.0]**, `PageValues` in **[0, 361.76]**, "
        "and `ProductRelated_Duration` reaches **63,973.52 seconds**. "
        "If we were using a distance-based classifier like **k-Nearest Neighbors (kNN)**, standardization "
        "(`StandardScaler`) or Min-Max scaling would be mandatory so that `ProductRelated_Duration` does not dominate "
        "distance calculations. However, in Tab 5 we use **Random Forest (`RandomForestClassifier`)**, a tree-based "
        "ensemble that splits each feature independently by threshold and is **invariant to monotonic feature scaling**. "
        "Therefore, numeric scaling is intentionally omitted from our Random Forest pipeline."
    )

    st.warning(
        "**Data Leakage Prevention Rule:** All demonstrations above are for exploratory understanding. "
        "During modelling (Tab 4 & Tab 5), every data-dependent transformation (`OneHotEncoder`, feature importance "
        "calculations, and the `RandomForestClassifier`) is fitted **strictly on the training set** inside a "
        "`scikit-learn` `Pipeline` and applied unchanged to the test set and to live user inputs in Tab 6."
    )


# ===========================================================================
# TAB 4 — FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.header("Tab 4: Feature Importance & Selection (Training Set Only)")
    st.markdown(
        f"To identify which browsing behaviours contribute most to predicting `Revenue`, we evaluate "
        f"feature relevance strictly on the **training set** ({n_train_sessions:,} sessions) to avoid any data leakage."
    )

    # Method 1: Random Forest Feature Importance (aggregated across OHE columns)
    rf_imp_df = compute_aggregated_rf_importance(full_model)

    # Method 2: Point-Biserial / Pearson Correlation with Target (Numeric features on training set)
    train_num_corr = (
        full_model["X_train"][NUMERIC_COLS]
        .corrwith(full_model["y_train"])
        .rename("Correlation_with_Revenue")
        .reset_index()
        .rename(columns={"index": "Feature"})
    )
    train_num_corr["Abs_Correlation"] = train_num_corr["Correlation_with_Revenue"].abs()
    train_num_corr = train_num_corr.sort_values("Abs_Correlation", ascending=False).reset_index(drop=True)
    train_num_corr["Rank"] = train_num_corr.index + 1

    # --- Report Figure 4: Side-by-Side Feature Importance & Correlation Panel ---
    st.subheader("Overview — Key Purchase Drivers Side by Side (Report Figure 4 — Training Set Only)")
    fig, (ax_rf, ax_cor) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: Top 12 Random Forest Importance (matching Report Figure 4A)
    top12_rf = rf_imp_df.head(12).sort_values("Importance", ascending=True)
    rf_cols = [
        "#E85D3F" if feat == rf_imp_df.iloc[0]["Feature"] else ("#3B6EA5" if t == "Numeric" else "#1F7A8C")
        for feat, t in zip(top12_rf["Feature"], top12_rf["Type"])
    ]
    bars_rf = ax_rf.barh(top12_rf["Feature"], top12_rf["Importance"], color=rf_cols, height=0.68)
    for bar, val in zip(bars_rf, top12_rf["Importance"]):
        ax_rf.text(
            val + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if val == top12_rf["Importance"].max() else "normal",
        )
    ax_rf.set_title("A. Random Forest Importance (Top 12, Train Set)", color="#0F2942", fontweight="bold")
    ax_rf.set_xlabel("Aggregated Gini Importance")
    ax_rf.set_xlim(0, top12_rf["Importance"].max() * 1.18)
    ax_rf.grid(axis="x", linestyle="--", alpha=0.35)
    ax_rf.legend(
        handles=[
            Patch(facecolor="#E85D3F", label="Top Predictor"),
            Patch(facecolor="#3B6EA5", label="Numeric"),
            Patch(facecolor="#1F7A8C", label="Categorical"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=8.2,
    )

    # Panel B: Correlation with Revenue (matching Report Figure 4B)
    c_plot_ov = train_num_corr.sort_values("Correlation_with_Revenue", ascending=True)
    cor_cols_ov = ["#E85D3F" if v < 0 else "#1F7A8C" for v in c_plot_ov["Correlation_with_Revenue"]]
    bars_cor = ax_cor.barh(c_plot_ov["Feature"], c_plot_ov["Correlation_with_Revenue"], color=cor_cols_ov, height=0.68)
    ax_cor.axvline(0, color="#1E293B", linewidth=0.9)
    for bar, val in zip(bars_cor, c_plot_ov["Correlation_with_Revenue"]):
        offset = 0.012 if val >= 0 else -0.012
        ax_cor.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8.3,
        )
    ax_cor.set_title("B. Correlation with Revenue (Train Set)", color="#0F2942", fontweight="bold")
    ax_cor.set_xlabel("Pearson / Point-Biserial Correlation (r)")
    ax_cor.set_xlim(
        min(c_plot_ov["Correlation_with_Revenue"].min() * 1.32, -0.25),
        max(c_plot_ov["Correlation_with_Revenue"].max() * 1.22, 0.55),
    )
    ax_cor.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "(Purpose: Reveals which visitor signals truly drive sales—combining Random Forest decision weight with "
        "positive/negative linear direction strictly on the training set.)"
    )

    st.subheader("1. Random Forest Feature Importance (All 17 Predictors — Training Set)")
    fi_col1, fi_col2 = st.columns([1.3, 1])
    with fi_col1:
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        plot_df = rf_imp_df.sort_values("Importance", ascending=True)
        bar_colors = [
            "#E85D3F" if f == rf_imp_df.iloc[0]["Feature"] else ("#3B6EA5" if t == "Numeric" else "#1F7A8C")
            for f, t in zip(plot_df["Feature"], plot_df["Type"])
        ]
        bars_all = ax.barh(plot_df["Feature"], plot_df["Importance"], color=bar_colors)
        for bar, val in zip(bars_all, plot_df["Importance"]):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.0)
        ax.set_xlim(0, plot_df["Importance"].max() * 1.16)
        ax.set_title("Random Forest Feature Importance — All 17 Predictors (Training Set Only)")
        ax.set_xlabel("Aggregated Gini Importance")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close(fig)

    with fi_col2:
        st.dataframe(
            rf_imp_df.style.format({"Importance": "{:.4f}"}),
            width="stretch",
            hide_index=True,
            height=420,
        )

    st.subheader("2. Correlation Coefficient Analysis (Numeric Predictors vs. Target — Training Set)")
    cor_col1, cor_col2 = st.columns([1.3, 1])
    with cor_col1:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        c_plot = train_num_corr.sort_values("Correlation_with_Revenue", ascending=True)
        c_colors = ["#E85D3F" if v < 0 else "#1F7A8C" for v in c_plot["Correlation_with_Revenue"]]
        bars_c2 = ax.barh(c_plot["Feature"], c_plot["Correlation_with_Revenue"], color=c_colors)
        ax.axvline(0, color="black", linewidth=0.8)
        for bar, val in zip(bars_c2, c_plot["Correlation_with_Revenue"]):
            offset = 0.012 if val >= 0 else -0.012
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}",
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=8.3,
            )
        ax.set_xlim(
            min(c_plot["Correlation_with_Revenue"].min() * 1.32, -0.25),
            max(c_plot["Correlation_with_Revenue"].max() * 1.22, 0.55),
        )
        ax.set_title("Correlation of Numeric Features with Revenue (Training Set)")
        ax.set_xlabel("Correlation Coefficient (r)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close(fig)

    with cor_col2:
        st.dataframe(
            train_num_corr[["Rank", "Feature", "Correlation_with_Revenue", "Abs_Correlation"]].style.format(
                {"Correlation_with_Revenue": "{:+.4f}", "Abs_Correlation": "{:.4f}"}
            ),
            width="stretch",
            hide_index=True,
        )

    pv_rf_imp = float(rf_imp_df.loc[rf_imp_df["Feature"] == "PageValues", "Importance"].iloc[0])
    pv_cor_val = float(train_num_corr.loc[train_num_corr["Feature"] == "PageValues", "Correlation_with_Revenue"].iloc[0])
    exit_cor_val = float(train_num_corr.loc[train_num_corr["Feature"] == "ExitRates", "Correlation_with_Revenue"].iloc[0])
    pr_cor_val = float(train_num_corr.loc[train_num_corr["Feature"] == "ProductRelated", "Correlation_with_Revenue"].iloc[0])

    st.subheader("Interpretation of Feature Rankings")
    st.markdown(
        f"""
        - **Why these two techniques fit our data:** Random Forest importance handles our mixed numeric and
          one-hot encoded categorical variables while capturing non-linear interactions; correlation coefficient
          analysis complements it by showing the **direction** (positive vs. negative) of each numeric predictor's
          linear relationship with `Revenue`.
        - **Most important predictors:** Both methods strongly agree that **`PageValues`** is by far the single
          strongest predictor of purchasing intention (RF importance = **{pv_rf_imp:.3f}** / **{pv_rf_imp * 100:.1f}%**,
          correlation *r* = **{pv_cor_val:+.2f}**).
          This aligns directly with our Tab 2 scatter plot, where purchasing sessions concentrated at positive `PageValues`.
        - **Secondary drivers:** **`ExitRates`** (negative correlation *r* = **{exit_cor_val:+.2f}**) and **`ProductRelated_Duration`** /
          **`ProductRelated`** (positive correlation *r* = **{pr_cor_val:+.2f}**) rank next, confirming that engaged shoppers who
          browse product pages without quickly exiting are much more likely to buy. Among categorical features,
          **`Month`** (seasonal peaks like November) carries the highest importance.
        - **Least important predictors:** `SpecialDay`, `Weekend`, and `Informational` contribute very little on their own.
        """
    )

    st.markdown("---")
    st.subheader("Optional Feature Selection Experiment: Full Set vs. Top-k Features")
    top_k = st.slider("Select number of top features (k) by Random Forest importance:", 3, 17, 8)
    top_k_features = tuple(rf_imp_df["Feature"].head(top_k).tolist())
    topk_model = train_random_forest_pipeline(df_clean, selected_features=top_k_features)

    comp_df = pd.DataFrame(
        {
            "Feature Set": [f"Full Feature Set (17 features)", f"Selected Top-{top_k} Features"],
            "Test Accuracy (%)": [
                round(full_model["accuracy"] * 100, 2),
                round(topk_model["accuracy"] * 100, 2),
            ],
            "Test Error Rate (%)": [
                round(full_model["error_rate"] * 100, 2),
                round(topk_model["error_rate"] * 100, 2),
            ],
        }
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)
    st.caption(
        f"**Selected Top-{top_k} features:** {', '.join(top_k_features)}. "
        "PCA is intentionally not applied because our dataset has only 10 numeric predictors and preserving "
        "original feature names is essential for business interpretability and the Tab 6 prediction form."
    )


# ===========================================================================
# TAB 5 — CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.header("Tab 5: How Accurate Is Our Purchase Prediction Model?")

    st.success(
        f"**Plain-English Summary:** Out of **{n_test_sessions:,} real visits** the model had never seen before, it correctly predicted "
        f"whether a purchase would happen **{full_model['accuracy'] * 100:.2f}%** of the time (**{full_model['error_rate'] * 100:.2f}%** error). "
        f"When the model flags someone as a likely buyer, it is right **{buyer_prec_pct:.1f}%** of the time — reliable enough to trigger targeted marketing actions."
    )

    mod_main, mod_side = st.columns([1.8, 1])

    with mod_main:
        st.subheader("1. Why We Chose Random Forest (In Simple Terms)")
        st.markdown(
            f"""
            We use a **Random Forest** model — think of it as a committee of **200 decision trees** voting on whether a visitor will buy:

            - **Fair Testing (80/20 Split):** The model learns from **80% of visits ({n_train_sessions:,})** and is tested on the remaining **20% ({n_test_sessions:,})** it has never seen, keeping the exact {no_buy_rate_pct:.1f}% / {buy_rate_pct:.1f}% buyer ratio in both groups (`random_state=42`, `stratify=y`).
            - **Zero Cheating (No Data Leakage):** All preparation steps (`OneHotEncoder` + `RandomForestClassifier`) run strictly inside a `scikit-learn` `Pipeline` fitted only on training visits.
            - **Scale Check Decision (Per Tab 3):** As established in **Tab 3 — Scale Check**, numeric normalization/standardization is intentionally **not applied** because Random Forest splits features via independent thresholds and is scale-invariant (unlike distance-based kNN).
            - **Why It Fits E-Commerce Data:**
              1. Handles both numbers (time spent, page values) and categories (month, visitor type) effortlessly.
              2. Spots real-life combinations (e.g., *high page value + low exit rate + November*).
              3. Not easily fooled by extreme outliers (like someone leaving a browser tab open for hours).
            """
        )

    with mod_side:
        st.subheader("Headline Test Results")
        t_m1, t_m2 = st.columns(2)
        t_m1.metric("Overall Accuracy", f"{full_model['accuracy'] * 100:.2f}%")
        t_m2.metric("Error Rate", f"{full_model['error_rate'] * 100:.2f}%")
        t_m3, t_m4 = st.columns(2)
        t_m3.metric("Buyer Precision", f"{buyer_prec_pct:.1f}%")
        t_m4.metric("ROC-AUC Score", f"{full_model['roc_auc']:.3f}")
        st.caption(
            f"Tested on **{n_test_sessions:,}** unseen sessions (vs. {no_buy_rate_pct:.2f}% baseline if always guessing 'No Purchase')."
        )

    st.markdown("---")

    # --- Section 2: Easy-to-Read Confusion Matrix + Business Threshold Slider ---
    st.subheader("2. Where Does the Model Succeed or Miss? (Confusion Matrix & Marketing Sensitivity)")
    st.markdown(
        "Adjust the **sensitivity slider** below to match your business strategy: "
        "**lower threshold (e.g. 0.30)** catches more potential buyers (great for low-cost reminders like free-shipping banners); "
        "**higher threshold (e.g. 0.65)** only flags very sure buyers (great when sending expensive discount coupons)."
    )
    threshold = st.slider(
        "Minimum Purchase Probability Needed to Flag a Visitor as a 'Likely Buyer':",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        key="model_threshold",
    )
    y_test_arr = full_model["y_test"].values
    y_proba_arr = full_model["y_proba"]
    y_pred_thr = (y_proba_arr >= threshold).astype(int)

    cm_thr = confusion_matrix(y_test_arr, y_pred_thr)
    cm_norm = cm_thr.astype(float) / cm_thr.sum(axis=1, keepdims=True) * 100.0
    acc_thr = accuracy_score(y_test_arr, y_pred_thr)
    prec_thr = precision_score(y_test_arr, y_pred_thr, zero_division=0)
    rec_thr = recall_score(y_test_arr, y_pred_thr, zero_division=0)
    f1_thr = f1_score(y_test_arr, y_pred_thr, zero_division=0)

    tm1, tm2, tm3, tm4 = st.columns(4)
    tm1.metric(f"Overall Accuracy", f"{acc_thr * 100:.2f}%")
    tm2.metric("Flagged Buyers Who Buy", f"{prec_thr * 100:.1f}%", help="Precision: out of everyone we predicted would buy, how many actually bought.")
    tm3.metric("Real Buyers Caught", f"{rec_thr * 100:.1f}%", help="Recall: out of all real buyers, what percentage our model spotted.")
    tm4.metric("Balance Score (F1)", f"{f1_thr:.3f}", help="Balanced score combining Precision and Recall.")

    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        cm_total = cm_thr.sum()
        cm_annot = np.array(
            [
                [f"{cm_thr[i, j]:,}\n({cm_thr[i, j] / cm_total * 100:.1f}%)" for j in range(2)]
                for i in range(2)
            ]
        )
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        sns.heatmap(
            cm_thr,
            annot=cm_annot,
            fmt="",
            cmap="Blues",
            linewidths=1.2,
            linecolor="white",
            xticklabels=["Pred: No Purchase", "Pred: Purchase"],
            yticklabels=["Actual: No Purchase", "Actual: Purchase"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — Counts & Share (N = {cm_total:,}, Thr = {threshold:.2f})")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.yticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: Report Figure 5 view — shows exact counts and overall share of correct predictions vs. missed buyers across all {n_test_sessions:,} unseen test visits.)"
        )

    with cm_col2:
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".1f",
            cmap="Oranges",
            vmin=0,
            vmax=100,
            linewidths=1.2,
            linecolor="white",
            xticklabels=["Pred: No Purchase", "Pred: Purchase"],
            yticklabels=["Actual: No Purchase", "Actual: Purchase"],
            ax=ax,
        )
        ax.set_title(f"Percentage Accuracy per Group (Threshold = {threshold:.2f})")
        ax.set_ylabel("What Actually Happened")
        ax.set_xlabel("What Our Model Predicted")
        plt.yticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: Shows the percentage caught inside each real group so rare buyers can be judged fairly alongside non-buyers.)"
        )

    st.subheader("Class-by-Class Performance Table (Default 0.50 Threshold)")
    rep = full_model["report"]
    rep_df = pd.DataFrame(
        {
            "Visitor Group": ["No Purchase (False)", "Purchase (True)"],
            "Precision (When Predicted, How Often Right?)": [
                f"{rep['No Purchase (False)']['precision'] * 100:.1f}%",
                f"{rep['Purchase (True)']['precision'] * 100:.1f}%",
            ],
            "Recall (How Many Real Cases Caught?)": [
                f"{rep['No Purchase (False)']['recall'] * 100:.1f}%",
                f"{rep['Purchase (True)']['recall'] * 100:.1f}%",
            ],
            "F1-Score": [
                round(rep["No Purchase (False)"]["f1-score"], 3),
                round(rep["Purchase (True)"]["f1-score"], 3),
            ],
            "Test Sessions": [
                int(rep["No Purchase (False)"]["support"]),
                int(rep["Purchase (True)"]["support"]),
            ],
        }
    )
    st.dataframe(rep_df, width="stretch", hide_index=True)

    st.markdown("---")

    # --- Section 3: Advanced Statistical Checks (Cleanly Grouped in Expander) ---
    with st.expander("🔬 Advanced Model Checks (ROC Curve, Precision-Recall & 5-Fold Stability Test)", expanded=False):
        st.markdown(
            f"These three extra checks verify that our **{full_model['accuracy'] * 100:.2f}% accuracy** is genuine, separates buyers cleanly, "
            "and holds up consistently across different test splits."
        )

        curve_c1, curve_c2 = st.columns(2)
        with curve_c1:
            fig, ax = plt.subplots(figsize=(5.6, 4.0))
            ax.plot(
                full_model["fpr"],
                full_model["tpr"],
                color="#E85D3F",
                linewidth=2.3,
                label=f"Random Forest (AUC = {full_model['roc_auc']:.3f})",
            )
            ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Coin-Flip Baseline (0.500)")
            ax.fill_between(full_model["fpr"], full_model["tpr"], alpha=0.12, color="#E85D3F")
            ax.set_title("ROC Curve — Separating Buyers vs. Non-Buyers")
            ax.set_xlabel("False Alarm Rate")
            ax.set_ylabel("Real Buyers Caught (True Positive Rate)")
            ax.legend(loc="lower right", frameon=True)
            ax.grid(True, linestyle="--", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "(Purpose: Checks how strongly the model ranks true buyers above non-buyers across all possible thresholds; closer to 1.00 is better.)"
            )

        with curve_c2:
            baseline_pr = y_test_arr.mean()
            fig, ax = plt.subplots(figsize=(5.6, 4.0))
            ax.plot(
                full_model["pr_rec"],
                full_model["pr_prec"],
                color="#2B6CB0",
                linewidth=2.3,
                label=f"Random Forest (AP = {full_model['avg_prec']:.3f})",
            )
            ax.axhline(baseline_pr, linestyle="--", color="#94A3B8", linewidth=1.3, label=f"No-Skill Baseline ({baseline_pr:.3f})")
            ax.fill_between(full_model["pr_rec"], full_model["pr_prec"], alpha=0.12, color="#2B6CB0")
            ax.set_title("Precision-Recall Curve (Focus on Real Buyers)")
            ax.set_xlabel("Share of Real Buyers Caught (Recall)")
            ax.set_ylabel("Accuracy Among Flagged Buyers (Precision)")
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.05)
            ax.legend(loc="upper right", frameon=True)
            ax.grid(True, linestyle="--", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "(Purpose: Shows the trade-off between catching more buyers and keeping marketing offers accurate.)"
            )

        diag_c1, diag_c2 = st.columns(2)
        with diag_c1:
            fig, ax = plt.subplots(figsize=(5.6, 3.9))
            sns.histplot(
                y_proba_arr[y_test_arr == 0],
                bins=25,
                stat="density",
                color="#4C78A8",
                alpha=0.55,
                kde=True,
                label="Actual: No Purchase",
                ax=ax,
            )
            sns.histplot(
                y_proba_arr[y_test_arr == 1],
                bins=25,
                stat="density",
                color="#E85D3F",
                alpha=0.55,
                kde=True,
                label="Actual: Purchase",
                ax=ax,
            )
            ax.axvline(threshold, color="#0F2942", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.2f}")
            ax.set_title("Predicted Purchase Score by Real Outcome")
            ax.set_xlabel("Model's Predicted Purchase Probability")
            ax.set_ylabel("Density")
            ax.legend(loc="upper center", frameon=True, fontsize=8.5)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "(Purpose: Visually confirms that real non-buyers cluster near 0% probability while real buyers score much higher.)"
            )

        with diag_c2:
            cv_df = run_stratified_cv(df_clean)
            mean_acc = cv_df["Accuracy (%)"].mean()
            std_acc = cv_df["Accuracy (%)"].std()
            mean_auc = cv_df["ROC-AUC"].mean()

            fig, ax = plt.subplots(figsize=(5.6, 3.9))
            bars = ax.bar(cv_df["Fold"], cv_df["Accuracy (%)"], color="#1F7A8C", width=0.55)
            ax.axhline(mean_acc, color="#E85D3F", linestyle="--", linewidth=1.8, label=f"Average = {mean_acc:.2f}% (±{std_acc:.2f}%)")
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
            ax.set_ylim(82, 95)
            ax.set_title("5-Fold Cross-Validation Stability Check")
            ax.set_ylabel("Accuracy (%)")
            ax.legend(loc="lower right", frameon=True)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                f"(Purpose: Confirms reliability across 5 separate test rounds — Average Accuracy = "
                f"{mean_acc:.2f}% ± {std_acc:.2f}%, Mean ROC-AUC = {mean_auc:.4f} — proving results are stable, not lucky.)"
            )

        st.dataframe(cv_df, width="stretch", hide_index=True)


# ===========================================================================
# TAB 6 — MAKE A PREDICTION
# ===========================================================================
with tab6:
    st.header("Tab 6: Make a Live Purchase Prediction")
    st.markdown(
        "Enter the characteristics of an online shopping session below and click **Predict Purchasing Intention**. "
        "Your inputs will pass through the exact same fitted `Pipeline` (encoding + Random Forest) used in Tab 5."
    )

    pred_form_col, pred_res_col = st.columns([2, 1])

    month_options = sorted(df_clean["Month"].unique().tolist())
    visitor_options = sorted(df_clean["VisitorType"].unique().tolist())
    os_options = sorted(df_clean["OperatingSystems"].unique().tolist(), key=lambda x: int(x))
    browser_options = sorted(df_clean["Browser"].unique().tolist(), key=lambda x: int(x))
    region_options = sorted(df_clean["Region"].unique().tolist(), key=lambda x: int(x))
    traffic_options = sorted(df_clean["TrafficType"].unique().tolist(), key=lambda x: int(x))

    with pred_form_col:
        with st.form("prediction_form"):
            st.subheader("Session Inputs")
            f1, f2, f3 = st.columns(3)

            with f1:
                page_values = st.number_input("PageValues", min_value=0.0, max_value=400.0, value=15.0, step=1.0)
                exit_rates = st.slider("ExitRates", min_value=0.0, max_value=0.20, value=0.02, step=0.005)
                bounce_rates = st.slider("BounceRates", min_value=0.0, max_value=0.20, value=0.01, step=0.005)
                special_day = st.slider("SpecialDay (0–1)", min_value=0.0, max_value=1.0, value=0.0, step=0.2)
                month = st.selectbox("Month", month_options, index=month_options.index("Nov") if "Nov" in month_options else 0)
                visitor_type = st.selectbox("VisitorType", visitor_options, index=visitor_options.index("Returning_Visitor"))

            with f2:
                product_related = st.number_input("ProductRelated (pages)", min_value=0, max_value=750, value=25, step=1)
                product_duration = st.number_input("ProductRelated_Duration (sec)", min_value=0.0, max_value=65000.0, value=900.0, step=30.0)
                administrative = st.number_input("Administrative (pages)", min_value=0, max_value=30, value=2, step=1)
                admin_duration = st.number_input("Administrative_Duration (sec)", min_value=0.0, max_value=3500.0, value=60.0, step=10.0)
                informational = st.number_input("Informational (pages)", min_value=0, max_value=25, value=0, step=1)
                info_duration = st.number_input("Informational_Duration (sec)", min_value=0.0, max_value=2600.0, value=0.0, step=10.0)

            with f3:
                weekend = st.selectbox("Weekend", ["False", "True"], index=0)
                operating_systems = st.selectbox("OperatingSystems (ID)", os_options, index=os_options.index("2") if "2" in os_options else 0)
                browser = st.selectbox("Browser (ID)", browser_options, index=browser_options.index("2") if "2" in browser_options else 0)
                region = st.selectbox("Region (ID)", region_options, index=region_options.index("1") if "1" in region_options else 0)
                traffic_type = st.selectbox("TrafficType (ID)", traffic_options, index=traffic_options.index("2") if "2" in traffic_options else 0)

            submitted = st.form_submit_button("Predict Purchasing Intention", type="primary", width="stretch")

    with pred_res_col:
        st.subheader("Model Reliability")
        r_m1, r_m2 = st.columns(2)
        r_m1.metric("Test Accuracy", f"{full_model['accuracy'] * 100:.2f}%")
        r_m2.metric("Error Rate", f"{full_model['error_rate'] * 100:.2f}%")
        st.caption("Keep these test-set metrics in mind when interpreting the prediction below.")
        st.markdown("---")

        st.subheader("Prediction Result")
        if submitted:
            input_df = pd.DataFrame(
                [
                    {
                        "Administrative": administrative,
                        "Administrative_Duration": admin_duration,
                        "Informational": informational,
                        "Informational_Duration": info_duration,
                        "ProductRelated": product_related,
                        "ProductRelated_Duration": product_duration,
                        "BounceRates": bounce_rates,
                        "ExitRates": exit_rates,
                        "PageValues": page_values,
                        "SpecialDay": special_day,
                        "Month": str(month),
                        "VisitorType": str(visitor_type),
                        "Weekend": str(weekend),
                        "OperatingSystems": str(operating_systems),
                        "Browser": str(browser),
                        "Region": str(region),
                        "TrafficType": str(traffic_type),
                    }
                ]
            )

            pred_class = int(full_model["pipeline"].predict(input_df)[0])
            pred_proba = full_model["pipeline"].predict_proba(input_df)[0]
            prob_no = float(pred_proba[0]) * 100
            prob_yes = float(pred_proba[1]) * 100

            if pred_class == 1:
                st.success(f"**Predicted Outcome: PURCHASE (`Revenue = True`)**\n\nEstimated probability of purchase: **{prob_yes:.1f}%**")
            else:
                st.info(f"**Predicted Outcome: NO PURCHASE (`Revenue = False`)**\n\nEstimated probability of no purchase: **{prob_no:.1f}%**")

            prob_df = pd.DataFrame(
                {
                    "Outcome": ["No Purchase (False)", "Purchase (True)"],
                    "Probability (%)": [prob_no, prob_yes],
                }
            )
            fig, ax = plt.subplots(figsize=(4.5, 2.8))
            bars = ax.barh(prob_df["Outcome"], prob_df["Probability (%)"], color=["#4C78A8", "#F58518"])
            ax.set_xlim(0, 105)
            ax.set_xlabel("Probability (%)")
            ax.set_title("Class Probabilities")
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("#### Recommended Real-Time Action")
            if prob_yes >= 60.0:
                st.success(
                    "**High Buying Intent:** Keep checkout fast and friction-free (show express checkout, delivery date, "
                    "or free-shipping reminder — no need to give away heavy discounts)."
                )
            elif prob_yes >= 30.0:
                st.warning(
                    "**Undecided / On-the-Fence Visitor:** Trigger a timely nudge before they leave — such as a "
                    "**5–10% limited-time coupon**, free-shipping threshold bar, or live support chat."
                )
            else:
                st.info(
                    "**Early Browser / Low Intent:** Avoid spending discount budget yet. Focus on helpful product "
                    "recommendations, customer reviews, and email/wishlist capture."
                )
        else:
            st.write("Adjust the session values on the left and click **Predict Purchasing Intention** to see the predicted outcome, probabilities, and recommended business action.")


# ===========================================================================
# TAB 7 — BUSINESS INSIGHTS & ACTION PLAN
# ===========================================================================
with tab7:
    st.header("Tab 7: What Did We Learn? — Business Insights & Action Plan")
    st.markdown(
        f"Data science only creates value when numbers turn into **clear decisions**. "
        f"Below are the **four biggest takeaways** from our **{n_total_sessions:,} stratified real shopping sessions** "
        f"(sampled from 12,330 UCI records) and a **step-by-step action plan** an e-commerce team can apply right away."
    )

    # Dynamic duration tier rates for Tab 7
    t7_bins = [-0.1, 0.0, 300.0, 1200.0, float("inf")]
    t7_labels = ["0s", "short", "medium", "long"]
    t7_tiers = pd.cut(df_clean["ProductRelated_Duration"], bins=t7_bins, labels=t7_labels)
    t7_rates = df_clean.groupby(t7_tiers, observed=True)[TARGET_COL].mean() * 100
    r_0s = float(t7_rates["0s"])
    r_short = float(t7_rates["short"])
    r_med = float(t7_rates["medium"])
    r_long = float(t7_rates["long"])
    long_vs_0s = r_long / max(r_0s, 0.1)
    r_be_t7 = float(df_clean[["BounceRates", "ExitRates"]].corr().iloc[0, 1])

    # --- Top 4 Insights KPI Strip ---
    ins1, ins2, ins3, ins4 = st.columns(4)
    ins1.metric("#1 Buyer Signal", top1_feat, f"{top1_imp_pct:.1f}% of model power")
    ins2.metric("20+ Min Browsing Lift", f"{r_long:.1f}% Buy Rate", f"{long_vs_0s:.0f}× higher than 0s")
    ins3.metric("Buyer vs. Non-Buyer Exit", f"{exit_med_true:.3f} vs {exit_med_false:.3f}", "Nearly half the exit rate")
    ins4.metric("Peak Month (November)", f"{nov_rate_pct:.1f}% Buy Rate", f"{nov_feb_ratio:.0f}× higher than Feb")

    st.markdown("---")

    # --- Structured Action Plan Table ---
    st.subheader("1. Goal-Oriented E-Commerce Action Plan")
    action_plan_df = pd.DataFrame(
        {
            "Priority": ["1 (Immediate)", "2 (High)", "3 (High)", "4 (Seasonal)"],
            "What the Data Shows": [
                f"{top1_feat} is #1 predictor ({top1_imp_pct:.1f}% importance); sessions with PageValues = 0 almost never buy.",
                f"Product browsing conversion jumps from {r_0s:.1f}% (0s) and {r_short:.1f}% (<5 min) to {r_med:.1f}% (5–20 min) and {r_long:.1f}% (>20 min).",
                f"Non-buyers have nearly 2× higher ExitRates (median {exit_med_false:.3f} vs. {exit_med_true:.3f}); BounceRates & ExitRates move together (r = {r_be_t7:.2f}).",
                f"November reaches {nov_rate_pct:.1f}% conversion (Black Friday peak) vs. February at {feb_rate_pct:.1f}%; Autumn strongly beats Spring.",
            ],
            "Target Audience": [
                "On-the-fence shoppers with 30%–60% predicted buy probability",
                "Short-stay product browsers (1–5 min) who haven't added to cart",
                "Visitors landing on high-exit / high-bounce product pages",
                "All traffic during Sep–Nov (peak) vs. Feb–Jun (off-season)",
            ],
            "Recommended Business Action": [
                "Trigger smart real-time nudges (free-shipping bar, 5% exit-intent coupon, or live chat) using our live model — avoid discounting high-certainty buyers.",
                "Deepen product engagement past the 5-minute mark with richer photos, size/comparison guides, and 'Frequently Bought Together' widgets.",
                "Audit top exit pages for slow load speed, hidden shipping fees, weak product descriptions, or checkout friction.",
                "Concentrate paid acquisition ads & inventory in Sep–Nov; run loyalty, bundles, and email reactivation in low months (Feb–Jun).",
            ],
            "Expected Business Impact": [
                "Higher conversion rate & lower cart abandonment without wasting discount margin",
                "More browsers cross into the 18%–23% high-converting engagement zone",
                "Lower bounce/exit leakage and better return on existing ad traffic",
                "Stronger Return on Ad Spend (ROAS) across the full calendar year",
            ],
        }
    )
    st.dataframe(action_plan_df, width="stretch", hide_index=True)
    st.caption(
        "(Purpose: Translates every major statistical finding from Tabs 1–5 into a prioritized, ready-to-execute action plan for marketing and UX teams.)"
    )

    st.markdown("---")

    # --- Interactive Business Impact / ROI Simulator ---
    st.subheader("2. Interactive Business Impact Simulator (What If We Act on These Insights?)")
    st.markdown(
        "Use the sliders below during a presentation to estimate how many **extra monthly orders and revenue** "
        "an online store could generate by acting on this model's insights."
    )

    sim_c1, sim_c2, sim_c3 = st.columns(3)
    with sim_c1:
        monthly_visits = st.slider("Monthly Store Sessions", min_value=5000, max_value=100000, value=25000, step=5000)
    with sim_c2:
        avg_order_value = st.slider("Average Order Value ($)", min_value=20, max_value=250, value=65, step=5)
    with sim_c3:
        conv_lift_pp = st.slider("Expected Conversion Lift (+ percentage points)", min_value=0.5, max_value=5.0, value=1.5, step=0.5)

    base_rate = float(df_raw[TARGET_COL].mean())  # ~15.47%
    new_rate = base_rate + (conv_lift_pp / 100.0)
    base_orders = int(round(monthly_visits * base_rate))
    new_orders = int(round(monthly_visits * new_rate))
    extra_orders = new_orders - base_orders
    extra_revenue = extra_orders * avg_order_value

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Current Est. Orders / Mo", f"{base_orders:,}", f"{base_rate * 100:.2f}% baseline")
    r2.metric("Projected Orders / Mo", f"{new_orders:,}", f"+{extra_orders:,} extra orders")
    r3.metric("Extra Monthly Revenue", f"${extra_revenue:,.0f}", f"+{conv_lift_pp:.1f} pp lift")
    r4.metric("Extra Annual Revenue", f"${extra_revenue * 12:,.0f}", "Projected 12-month impact")

    sim_plot_col, sim_note_col = st.columns([1.6, 1])
    with sim_plot_col:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        labels_sim = ["Current Baseline\n(No Targeted Action)", f"With Action Plan\n(+{conv_lift_pp:.1f} pp Conversion Lift)"]
        revs = [base_orders * avg_order_value, new_orders * avg_order_value]
        bars = ax.bar(labels_sim, revs, color=["#4C78A8", "#E85D3F"], width=0.48)
        for bar, val in zip(bars, revs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(revs) * 0.025,
                f"${val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title("Estimated Monthly Revenue: Baseline vs. Data-Driven Action Plan")
        ax.set_ylabel("Monthly Revenue ($)")
        ax.set_ylim(0, max(revs) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: Visualizes the concrete financial upside of combining real-time buyer prediction with UX and seasonal campaign actions.)"
        )

    with sim_note_col:
        st.markdown("#### Executive Takeaway")
        st.info(
            f"Because **{no_buy_rate_pct:.1f}%** of sessions currently leave without buying, even a modest **+{conv_lift_pp:.1f} percentage point** "
            "improvement from fixing high-exit pages and nudging undecided high-intent visitors creates substantial "
            "recurring revenue — **without spending extra money to buy new website traffic**."
        )
