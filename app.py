import matplotlib.pyplot as plt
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
    "Administrative": "Number of administrative pages visited (e.g., account management).",
    "Administrative_Duration": "Total time (seconds) spent on administrative pages.",
    "Informational": "Number of informational pages visited (e.g., about us, contact).",
    "Informational_Duration": "Total time (seconds) spent on informational pages.",
    "ProductRelated": "Number of product-related pages visited during the session.",
    "ProductRelated_Duration": "Total time (seconds) spent on product-related pages.",
    "BounceRates": "Average bounce rate of pages visited (Google Analytics metric, 0–0.2).",
    "ExitRates": "Average exit rate of pages visited (Google Analytics metric, 0–0.2).",
    "PageValues": "Average value of web pages visited before completing a transaction.",
    "SpecialDay": "Closeness of the session date to a special shopping day (0–1).",
    "Month": "Month of the year in which the session took place.",
    "OperatingSystems": "Operating system identifier used by the visitor (categorical code).",
    "Browser": "Web browser identifier used by the visitor (categorical code).",
    "Region": "Geographic region identifier of the visitor (categorical code).",
    "TrafficType": "Traffic source identifier (e.g., direct, banner, search; categorical code).",
    "VisitorType": "Visitor category: Returning_Visitor, New_Visitor, or Other.",
    "Weekend": "Boolean flag indicating whether the session occurred on a weekend.",
    "Revenue": "Target variable: True if the session ended with a purchase, False otherwise.",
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
        1. **Data Overview** — Problem, schema & target balance  
        2. **Data Visualization** — Distributions & class patterns  
        3. **Data Pre-processing** — Cleaning, correlations & scaling  
        4. **Feature Importance** — Key drivers of purchase intent  
        5. **Classification Model** — Leakage-free Random Forest  
        6. **Make a Prediction** — Live session purchase predictor
        """
    )

# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🛒 Online Shoppers Purchasing Intention Classifier</h1>
        <p>An interactive <strong>CRISP-DM</strong> data science application predicting whether an e-commerce
        visitor session will end in a purchase (<code>Revenue</code>) — powered by a leakage-free Random Forest pipeline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# ===========================================================================
# TAB 1 — DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("Tab 1: Data Overview & Problem Definition")

    st.info(
        f"**At a Glance — Data Source, Project Purpose & Model Accuracy**\n\n"
        f"- **Data Source:** Real 1-year e-commerce Google Analytics clickstream records obtained from the "
        f"[UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) "
        f"(Sakar et al., 2019; CC BY 4.0) — **12,330 unique sessions**, 17 predictors, binary target `Revenue`.\n"
        f"- **Project Purpose:** Predict in real time whether a visitor browsing session will end in a completed purchase "
        f"(`Revenue = True`), helping e-commerce, marketing, and UX teams personalize offers and reduce cart abandonment.\n"
        f"- **Model Accuracy:** Evaluated on **2,441 unseen test sessions** via a leakage-free Random Forest pipeline, "
        f"achieving **{full_model['accuracy'] * 100:.2f}% Test Accuracy** (**{full_model['error_rate'] * 100:.2f}% Error Rate**, "
        f"ROC-AUC = **{full_model['roc_auc']:.3f}**) — nearly 6 points above the 84.53% majority-class baseline."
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

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("Columns, Data Types & Variable Roles")
        schema_df = pd.DataFrame(
            {
                "Column": df_raw.columns,
                "Role": ["Target" if c == TARGET_COL else "Predictor" for c in df_raw.columns],
                "Logical Type": [
                    "Target (Binary)"
                    if c == TARGET_COL
                    else ("Numeric" if c in NUMERIC_COLS else "Categorical")
                    for c in df_raw.columns
                ],
                "Raw Dtype": [str(df_raw[c].dtype) for c in df_raw.columns],
                "Description": [FEATURE_DESCRIPTIONS[c] for c in df_raw.columns],
            }
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)

    with col_right:
        st.subheader("Target Class Distribution (`Revenue`)")
        target_counts = df_raw[TARGET_COL].value_counts()
        target_pct = df_raw[TARGET_COL].value_counts(normalize=True) * 100
        dist_df = pd.DataFrame(
            {
                "Class": ["No Purchase (False)", "Purchase (True)"],
                "Session Count": [int(target_counts[False]), int(target_counts[True])],
                "Percentage (%)": [round(target_pct[False], 2), round(target_pct[True], 2)],
            }
        )
        st.dataframe(dist_df, width="stretch", hide_index=True)

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        colors = ["#4C78A8", "#F58518"]
        bars = ax.bar(dist_df["Class"], dist_df["Session Count"], color=colors, width=0.55)
        for bar, pct in zip(bars, dist_df["Percentage (%)"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 200,
                f"{int(bar.get_height()):,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_title("Class Distribution of Target Variable (Revenue)")
        ax.set_ylabel("Number of Sessions")
        ax.set_ylim(0, max(dist_df["Session Count"]) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To visualize natural e-commerce class imbalance—84.5% non-buyers vs. 15.5% buyers—which "
            "justifies stratified splitting and evaluating Precision/Recall alongside Accuracy.)"
        )

        st.info(
            "The dataset is naturally imbalanced (**84.5% No Purchase** vs. **15.5% Purchase**), "
            "which mirrors real-world e-commerce conversion rates. Because of this imbalance, we use a "
            "**stratified** train/test split in Tab 5 and inspect precision/recall alongside overall accuracy."
        )

    st.subheader("Summary Statistics of Numeric Features (`describe()`)")
    st.dataframe(df_raw[NUMERIC_COLS].describe().T.round(3), width="stretch")


# ===========================================================================
# TAB 2 — DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.header("Tab 2: Exploratory Data Visualization")
    st.markdown(
        "Below are seven visual perspectives (**Scatter Plot**, **Histogram**, **Box Plot**, **Monthly Seasonality**, "
        "**2×2 Multi-Feature Box Plot Panel**, **Violin Plot**, and **Categorical Conversion Rate**) examining how "
        "browsing metrics behave and separate purchasing (`True`) from non-purchasing (`False`) sessions."
    )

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
    with c2_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        sns.histplot(
            data=df_raw,
            x=hist_var,
            bins=n_bins,
            kde=True,
            color="#4C78A8",
            ax=ax,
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
        skew_val = df_raw[hist_var].skew()
        med_val = df_raw[hist_var].median()
        mean_val = df_raw[hist_var].mean()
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
            "Conversion rates vary dramatically across the calendar year: **November** peaks at **25.4%** "
            "(driven by Black Friday and pre-holiday shopping), more than **15× higher** than **February (1.6%)**. "
            "Autumn months (`Sep`, `Oct`, `Nov`) consistently outperform spring (`Mar`, `May`). This strong seasonal "
            "pattern explains why `Month` ranks as the **#1 categorical predictor** in Tab 4."
        )

    st.markdown("---")

    # --- Chart 5: Multi-Feature Box Plot Panel (Top 4 Numeric Drivers) ---
    st.subheader("5. Multi-Feature Box Plot Panel — Key Behavioural Drivers by Revenue")
    grid_outliers = st.checkbox("Show extreme outliers on 2×2 Box Plot panel", value=False, key="grid_box_fliers")
    key_box_cols = ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration"]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8))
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

    # --- Technique 1: Missing Values & Deduplication ---
    st.subheader("1. Missing Value Check & Duplicate Session Removal")
    missing_total = int(df_raw.isnull().sum().sum())
    dup_count = int(df_raw.duplicated().sum())

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Before Cleaning**")
        st.write(f"- Rows: **{len(df_raw):,}**")
        st.write(f"- Missing values across all 18 columns: **{missing_total}** *(explicitly verified: no imputation required)*")
        st.write(f"- Exact duplicate rows detected: **{dup_count}**")
    with col_m2:
        st.markdown("**After Deduplication**")
        st.write(f"- Rows: **{len(df_clean):,}** (`-{dup_count}` duplicate records removed)")
        st.write("- Missing values: **0**")
        st.write("- Exact duplicate rows: **0**")

    st.caption(
        "**Why applied:** Removing exact duplicate rows before splitting prevents the same identical session "
        "from appearing in both the training and test sets, which would otherwise cause subtle data leakage and "
        "inflate test accuracy. Because there are zero missing values, no imputation is needed."
    )

    st.markdown("---")

    # --- Technique 2: Correlation Analysis + Heatmap ---
    st.subheader("2. Correlation Analysis of Numeric Variables (Heatmap)")
    corr_matrix = df_clean[NUMERIC_COLS].corr(numeric_only=True)
    ch_plot, ch_text = st.columns([2, 1])
    with ch_plot:
        fig, ax = plt.subplots(figsize=(8.5, 6.0))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
            annot_kws={"size": 8.5},
            ax=ax,
        )
        ax.set_title("Pearson Correlation Heatmap of Numeric Predictors")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with ch_text:
        st.markdown("#### Key Correlation Findings")
        st.markdown(
            """
            - **`BounceRates` & `ExitRates` (r = 0.91):** Very strong positive correlation—pages where users bounce immediately also have high exit rates.
            - **`ProductRelated` & `ProductRelated_Duration` (r = 0.86):** Strong positive correlation—viewing more product pages naturally increases total time spent.
            - **`Informational` & `Informational_Duration` (r = 0.62)** and **`Administrative` & `Administrative_Duration` (r = 0.60):** Moderate-to-strong count/duration pairs.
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
        "To identify which browsing behaviours contribute most to predicting `Revenue`, we evaluate "
        "feature relevance strictly on the **training set** (9,764 sessions) to avoid any data leakage."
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

    st.subheader("1. Random Forest Feature Importance (All 17 Predictors — Training Set)")
    fi_col1, fi_col2 = st.columns([1.3, 1])
    with fi_col1:
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        plot_df = rf_imp_df.sort_values("Importance", ascending=True)
        bar_colors = ["#4C78A8" if t == "Numeric" else "#72B7B2" for t in plot_df["Type"]]
        ax.barh(plot_df["Feature"], plot_df["Importance"], color=bar_colors)
        ax.set_title("Random Forest Feature Importance (Training Set Only)")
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
        c_colors = ["#E45756" if v < 0 else "#54A24B" for v in c_plot["Correlation_with_Revenue"]]
        ax.barh(c_plot["Feature"], c_plot["Correlation_with_Revenue"], color=c_colors)
        ax.axvline(0, color="black", linewidth=0.8)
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

    st.subheader("Interpretation of Feature Rankings")
    st.markdown(
        """
        - **Why these two techniques fit our data:** Random Forest importance handles our mixed numeric and
          one-hot encoded categorical variables while capturing non-linear interactions; correlation coefficient
          analysis complements it by showing the **direction** (positive vs. negative) of each numeric predictor's
          linear relationship with `Revenue`.
        - **Most important predictors:** Both methods strongly agree that **`PageValues`** is by far the single
          strongest predictor of purchasing intention (RF importance ≈ **0.35**, correlation *r* ≈ **+0.49**).
          This aligns directly with our Tab 2 scatter plot, where purchasing sessions concentrated at positive `PageValues`.
        - **Secondary drivers:** **`ExitRates`** (negative correlation *r* ≈ **−0.21**) and **`ProductRelated_Duration`** /
          **`ProductRelated`** (positive correlation *r* ≈ **+0.15**) rank next, confirming that engaged shoppers who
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
    st.header("Tab 5: Classification Model, Confusion Matrix & Statistical Tests")

    mod_main, mod_side = st.columns([1.8, 1])

    with mod_main:
        st.subheader("1. Model Design & Justification")
        st.markdown(
            """
            We built our classifier using **Random Forest (`RandomForestClassifier`)** inside a leakage-free
            `scikit-learn` `Pipeline`:

            - **Train / Test Split:** Stratified **80% training / 20% test** split (`random_state=42`, `stratify=y`)
              performed *before* any encoding or fitting so class proportions (~84.5% / ~15.5%) match in both sets.
            - **Leakage-Free Pre-processing:** `ColumnTransformer` passes numeric features unchanged (per our
              Tab 3 Scale Check decision) and applies `OneHotEncoder(handle_unknown='ignore')` to the 7 categorical
              features, fitted strictly on `X_train`.
            - **Why Random Forest?**
              1. Works naturally with mixed numeric and one-hot encoded categorical features.
              2. Captures non-linear interactions (e.g., high `PageValues` combined with low `ExitRates` in peak months).
              3. Invariant to feature scales and robust to the heavily skewed web-duration outliers observed in Tab 2.
            """
        )

    with mod_side:
        st.subheader("Test Set Summary (Default 0.50 Threshold)")
        t_m1, t_m2 = st.columns(2)
        t_m1.metric("Test Accuracy", f"{full_model['accuracy'] * 100:.2f}%")
        t_m2.metric("Error Rate", f"{full_model['error_rate'] * 100:.2f}%")
        t_m3, t_m4 = st.columns(2)
        t_m3.metric("ROC-AUC", f"{full_model['roc_auc']:.3f}")
        t_m4.metric("Avg Precision (PR-AUC)", f"{full_model['avg_prec']:.3f}")
        st.caption(
            f"Evaluated on **{len(full_model['y_test']):,}** unseen test sessions "
            f"(trained on **{len(full_model['y_train']):,}** sessions, 200 trees, `random_state=42`)."
        )

    st.markdown("---")

    # --- Section 2: Interactive Threshold & Dual Confusion Matrix Test ---
    st.subheader("2. Confusion Matrix Test (Raw Counts & Row-Normalized %) + Interactive Threshold")
    threshold = st.slider(
        "Decision Probability Threshold for Predicting Purchase (`Revenue = True`):",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        key="model_threshold",
        help="Default is 0.50. Lowering the threshold catches more buyers (higher Recall) at the cost of more false alarms (lower Precision).",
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
    tm1.metric(f"Accuracy @ {threshold:.2f}", f"{acc_thr * 100:.2f}%")
    tm2.metric(f"Purchase Precision @ {threshold:.2f}", f"{prec_thr:.3f}")
    tm3.metric(f"Purchase Recall @ {threshold:.2f}", f"{rec_thr:.3f}")
    tm4.metric(f"Purchase F1 @ {threshold:.2f}", f"{f1_thr:.3f}")

    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        sns.heatmap(
            cm_thr,
            annot=True,
            fmt="d",
            cmap="Blues",
            linewidths=1.2,
            linecolor="white",
            xticklabels=["Pred: No Purchase", "Pred: Purchase"],
            yticklabels=["Actual: No Purchase", "Actual: Purchase"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — Raw Counts (Threshold = {threshold:.2f})")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.yticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To inspect exact True Negatives, False Positives, False Negatives, and True Positives "
            "on the 2,441 unseen test sessions.)"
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
        ax.set_title(f"Confusion Matrix — Row-Normalized % (Threshold = {threshold:.2f})")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.yticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To view per-class recall percentages directly—accounting for the 84.5% vs. 15.5% "
            "class imbalance in the test set.)"
        )

    st.subheader("Detailed Class Metrics (Default 0.50 Threshold)")
    rep = full_model["report"]
    rep_df = pd.DataFrame(
        {
            "Class": ["No Purchase (False)", "Purchase (True)"],
            "Precision": [
                round(rep["No Purchase (False)"]["precision"], 3),
                round(rep["Purchase (True)"]["precision"], 3),
            ],
            "Recall": [
                round(rep["No Purchase (False)"]["recall"], 3),
                round(rep["Purchase (True)"]["recall"], 3),
            ],
            "F1-Score": [
                round(rep["No Purchase (False)"]["f1-score"], 3),
                round(rep["Purchase (True)"]["f1-score"], 3),
            ],
            "Support": [
                int(rep["No Purchase (False)"]["support"]),
                int(rep["Purchase (True)"]["support"]),
            ],
        }
    )
    st.dataframe(rep_df, width="stretch", hide_index=True)

    st.markdown("---")

    # --- Section 3: ROC Curve & Precision-Recall Curve ---
    st.subheader("3. Discrimination Tests — ROC Curve & Precision-Recall Curve")
    curve_c1, curve_c2 = st.columns(2)
    with curve_c1:
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        ax.plot(
            full_model["fpr"],
            full_model["tpr"],
            color="#E85D3F",
            linewidth=2.3,
            label=f"Random Forest (AUC = {full_model['roc_auc']:.3f})",
        )
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Random Baseline (AUC = 0.500)")
        ax.fill_between(full_model["fpr"], full_model["tpr"], alpha=0.12, color="#E85D3F")
        ax.set_title("ROC Curve (Unseen Test Set)")
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend(loc="lower right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To measure threshold-independent discrimination between buyers and non-buyers; "
            "an AUC above 0.90 indicates strong ranking capability across all thresholds.)"
        )

    with curve_c2:
        baseline_pr = y_test_arr.mean()
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        ax.plot(
            full_model["pr_rec"],
            full_model["pr_prec"],
            color="#2B6CB0",
            linewidth=2.3,
            label=f"Random Forest (AP = {full_model['avg_prec']:.3f})",
        )
        ax.axhline(baseline_pr, linestyle="--", color="#94A3B8", linewidth=1.3, label=f"No-Skill Baseline ({baseline_pr:.3f})")
        ax.fill_between(full_model["pr_rec"], full_model["pr_prec"], alpha=0.12, color="#2B6CB0")
        ax.set_title("Precision-Recall Curve (Imbalanced Class Focus)")
        ax.set_xlabel("Recall (Purchase Class)")
        ax.set_ylabel("Precision (Purchase Class)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To evaluate minority-class (Purchase) trade-offs between Precision and Recall, "
            "which is especially informative under e-commerce class imbalance.)"
        )

    st.markdown("---")

    # --- Section 4: Predicted Probability Separation & 5-Fold CV Stability Test ---
    st.subheader("4. Probability Separation & 5-Fold Stratified Cross-Validation Stability Test")
    diag_c1, diag_c2 = st.columns(2)

    with diag_c1:
        fig, ax = plt.subplots(figsize=(5.8, 4.1))
        sns.histplot(
            y_proba_arr[y_test_arr == 0],
            bins=25,
            stat="density",
            color="#4C78A8",
            alpha=0.55,
            kde=True,
            label="Actual: No Purchase (False)",
            ax=ax,
        )
        sns.histplot(
            y_proba_arr[y_test_arr == 1],
            bins=25,
            stat="density",
            color="#E85D3F",
            alpha=0.55,
            kde=True,
            label="Actual: Purchase (True)",
            ax=ax,
        )
        ax.axvline(threshold, color="#0F2942", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.2f}")
        ax.set_title("Predicted Purchase Probability by True Class")
        ax.set_xlabel("Predicted Probability of Purchase")
        ax.set_ylabel("Density")
        ax.legend(loc="upper center", frameon=True, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "(Purpose: To verify how cleanly the classifier's predicted probabilities separate real buyers "
            "from non-buyers around the chosen decision threshold.)"
        )

    with diag_c2:
        cv_df = run_stratified_cv(df_clean)
        mean_acc = cv_df["Accuracy (%)"].mean()
        std_acc = cv_df["Accuracy (%)"].std()
        mean_auc = cv_df["ROC-AUC"].mean()

        fig, ax = plt.subplots(figsize=(5.8, 4.1))
        bars = ax.bar(cv_df["Fold"], cv_df["Accuracy (%)"], color="#1F7A8C", width=0.55)
        ax.axhline(mean_acc, color="#E85D3F", linestyle="--", linewidth=1.8, label=f"Mean = {mean_acc:.2f}% (±{std_acc:.2f}%)")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_ylim(82, 95)
        ax.set_title("5-Fold Stratified Cross-Validation Accuracy")
        ax.set_ylabel("Test Fold Accuracy (%)")
        ax.legend(loc="lower right", frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"(Purpose: To prove model stability across five independent stratified folds — Mean Accuracy = "
            f"{mean_acc:.2f}% ± {std_acc:.2f}%, Mean ROC-AUC = {mean_auc:.4f} — confirming results are not due to a single lucky split.)"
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
        else:
            st.write("Adjust the session values on the left and click **Predict Purchasing Intention** to see the model's classification and class probabilities.")
