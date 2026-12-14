import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Page Configuration & Global Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Shoppers Purchasing Intention Classifier",
    page_icon="🛒",
    layout="wide",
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
    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred)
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
        "accuracy": acc,
        "error_rate": err,
        "confusion_matrix": cm,
        "report": report,
        "num_feats": num_feats,
        "cat_feats": cat_feats,
    }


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
st.title("Online Shoppers Purchasing Intention Classifier")
st.markdown(
    "An interactive **CRISP-DM** data science application predicting whether an e-commerce "
    "visitor session will end in a purchase (`Revenue`)."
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
        "Below are three visual perspectives (**Scatter Plot**, **Histogram**, and **Box Plot**) "
        "examining how browsing metrics behave and how they separate purchasing (`True`) from non-purchasing (`False`) sessions."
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



with tab3:
    st.info("3. Data Pre-processing is scheduled for the next development milestone.")

with tab4:
    st.info("4. Feature Importance is scheduled for the next development milestone.")

with tab5:
    st.info("5. Classification Model is scheduled for the next development milestone.")

with tab6:
    st.info("6. Make a Prediction is scheduled for the next development milestone.")
