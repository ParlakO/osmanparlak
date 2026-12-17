# Online Shoppers Purchasing Intention Classifier

**Course:** Programming for Data Science (YBSB3003) — Term Project  
**Student Name:** Osman Parlak  
**Student Number:** 0515240012  
**GitHub Repository:** https://github.com/ParlakO/pds-streamlit-0515240012  
**Live Streamlit App:** https://parlako-pds-streamlit-0515240012-app-8mdmz2.streamlit.app/  
**Project Report (PDF):** [Project_Report_Osman_Parlak_0515240012.pdf](Project_Report_Osman_Parlak_0515240012.pdf)

---

## 1. Project Overview

In modern e-commerce, only a small fraction of website visitors complete a purchase during a browsing session. Understanding which behavioural signals (such as page values, time spent on product pages, bounce/exit rates, and seasonality) distinguish buyers from non-buyers allows online retailers to optimize marketing spend, trigger timely user engagement, and improve conversion rates.

This interactive **Streamlit** web application walks through an end-to-end **CRISP-DM** classification workflow on the **Online Shoppers Purchasing Intention Dataset**, from data exploration and visual analysis to leakage-free pre-processing, feature importance ranking, Random Forest classification, and real-time session purchase prediction.

---

## 2. Dataset Information & Data Reduction Rationale

- **Dataset Name:** Online Shoppers Purchasing Intention Dataset
- **Source:** [UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Original Citation:** Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31(10), 6893–6908.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Original Size → Reduced Sample Size:** 12,330 raw sessions → 12,205 unique sessions (125 exact duplicates removed) → **5,000 rows × 18 columns** (17 predictive features + 1 binary target `Revenue`) via **stratified random sampling (`random_state=42`)**.
- **Reason for Data Reduction:** Reducing the dataset by ~60% to 5,000 stratified sessions ensures fast, responsive interactive visualization, 200-tree Random Forest training, and 5-fold cross-validation on shared Streamlit Community Cloud hardware while preserving the exact real-world buyer ratio (**84.36% No Purchase / 15.64% Purchase**), seasonal trends, and ~90.0% test accuracy.
- **Row Definition:** Each row represents a single unique user's browsing session on an e-commerce website over a one-year period.
- **Target Variable:** `Revenue` (`True` = session ended with a purchase; `False` = no purchase).

---

## 3. Application Structure

The application is organized into seven interactive tabs following the CRISP-DM workflow:

1. **Tab 1 — Data Overview:** Data source, data reduction rationale, problem relevance, dataset preview, shape, data types, summary statistics, and target class distribution.
2. **Tab 2 — Data Visualization:** Interactive Scatter Plot, Histogram, Box Plot, Monthly Seasonality, 2×2 Multi-Feature Box Plot Panel, Violin Plot, and Categorical Conversion Rate views.
3. **Tab 3 — Data Pre-processing:** Data reduction & quality audit, correlation heatmap, categorical encoding, duration binning, scale check, and data leakage prevention note.
4. **Tab 4 — Feature Importance & Selection:** Training-set-only Random Forest feature importance and correlation ranking with sorted tables, bar charts, interpretation, and interactive top-k comparison.
5. **Tab 5 — Classification Model:** Stratified 80/20 train/test split (4,000 train / 1,000 test, `random_state=42`), leakage-free `scikit-learn` `Pipeline` + `ColumnTransformer` with `RandomForestClassifier`, dual Confusion Matrices with interactive threshold slider, and expandable ROC, Precision-Recall, and 5-fold cross-validation checks.
6. **Tab 6 — Make a Prediction:** Interactive form to input session attributes, view the predicted purchase outcome and probabilities, and receive a real-time recommended business action.
7. **Tab 7 — Insights & Action Plan:** Top dataset takeaways, prioritized 4-step e-commerce action plan, and interactive conversion-lift revenue simulator.

---

## 4. How to Run Locally

1. Clone this repository:
   ```bash
   git clone https://github.com/ParlakO/pds-streamlit-0515240012.git
   cd pds-streamlit-0515240012
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

---

## 5. References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
2. Streamlit Documentation. https://docs.streamlit.io
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org/stable/
4. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering. https://matplotlib.org/
5. Waskom, M. L. (2021). *Seaborn: statistical data visualization*. Journal of Open Source Software. https://seaborn.pydata.org/
6. Kartal, E. (2026). *YBSB3003 Programming for Data Science Lecture Notes* (Data Visualization, Data Preprocessing, Feature Selection, Building Interactive Web Apps with Python). Istanbul University, Faculty of Economics, MIS.
