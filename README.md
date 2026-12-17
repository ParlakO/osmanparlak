# Online Shoppers Purchasing Intention Classifier

**Course:** Programming for Data Science (YBSB3003) — Term Project  
**Student Name:** Osman Parlak  
**Student Number:** 0515240012  
**GitHub Repository:** https://github.com/ParlakO/pds-streamlit-0515240012  
**Live Streamlit App:** https://parlako-pds-streamlit-0515240012-app-8mdnu2.streamlit.app  
**Project Report (PDF):** [Project_Report_Osman_Parlak_0515240012.pdf](Project_Report_Osman_Parlak_0515240012.pdf)

---

## 1. Project Overview

In modern e-commerce, only a small fraction of website visitors complete a purchase during a browsing session. Understanding which behavioural signals (such as page values, time spent on product pages, bounce/exit rates, and seasonality) distinguish buyers from non-buyers allows online retailers to optimize marketing spend, trigger timely user engagement, and improve conversion rates.

This interactive **Streamlit** web application walks through an end-to-end **CRISP-DM** classification workflow on the **Online Shoppers Purchasing Intention Dataset**, from data exploration and visual analysis to leakage-free pre-processing, feature importance ranking, Random Forest classification, and real-time session purchase prediction.

---

## 2. Dataset Information

- **Dataset Name:** Online Shoppers Purchasing Intention Dataset
- **Source:** [UCI Machine Learning Repository (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Original Citation:** Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31(10), 6893–6908.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Size:** 12,330 rows × 18 columns (17 predictive features + 1 binary target `Revenue`)
- **Row Definition:** Each row represents a single unique user's browsing session on an e-commerce website over a one-year period.
- **Target Variable:** `Revenue` (`True` = session ended with a purchase; `False` = no purchase).

---

## 3. Application Structure

The application is organized into six interactive tabs following the course workflow:

1. **Tab 1 — Data Overview:** Problem relevance, dataset preview, shape, data types, summary statistics, and target class distribution.
2. **Tab 2 — Data Visualization:** Interactive Scatter Plot, Histogram, and Box Plot comparing classes, each paired with concise analytical interpretations.
3. **Tab 3 — Data Pre-processing:** Correlation analysis with heatmap, missing value & duplicate check, categorical encoding & numeric discretization (before/after views), scale check, and data leakage prevention note.
4. **Tab 4 — Feature Importance & Selection:** Training-set-only Random Forest feature importance and point-biserial/Pearson correlation ranking with sorted tables, bar charts, interpretation, and optional top-k feature comparison.
5. **Tab 5 — Classification Model:** Stratified 80/20 train/test split (`random_state=42`), leakage-free `scikit-learn` `Pipeline` + `ColumnTransformer` with `RandomForestClassifier`, model justification, and test-set Accuracy & Error Rate displayed beside the model.
6. **Tab 6 — Make a Prediction:** Interactive form to input session attributes, apply the exact same fitted pipeline, and view the predicted purchase outcome and class probabilities alongside model reliability metrics.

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

---

## 6. AI Use Statement

AI assistance (Google Gemini) was used as a development helper during this project for structuring the Streamlit layout, reviewing scikit-learn `Pipeline` and `ColumnTransformer` syntax to prevent data leakage, and formatting the technical documentation and PDF report. All dataset analyses, pre-processing decisions, feature importance interpretations, and model outputs (Random Forest test accuracy **90.25%**, error rate **9.75%** on 2,441 unseen test sessions) were executed locally, inspected, and verified against the actual dataset results before submission.
