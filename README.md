# Predictive Risk Modeling — Coronary Heart Disease (CHD) Risk Assessment

A machine learning pipeline that predicts 10-year Coronary Heart Disease (CHD) risk from patient demographic, behavioral, and clinical health indicators using **Logistic Regression**, **Principal Component Analysis (PCA)**, and **GridSearchCV** hyperparameter optimization.

## Problem Statement
Cardiovascular disease remains a leading global cause of mortality, making early identification of high-risk individuals essential for preventive care. Using Framingham Heart Study clinical attributes (blood pressure, cholesterol, glucose, smoking habits, BMI, and comorbidities), this project builds an interpretable classification pipeline that balances overall predictive accuracy (~85%) with precision and recall evaluation under class imbalance.

## Key Highlights
- **Robust Preprocessing & EDA:** Handled missing clinical values via type-aware imputation (median for continuous metrics, mode for binary flags), capped extreme outliers at the 1st/99th percentiles, and analyzed risk factor distributions and multicollinearity.
- **Clinical Feature Engineering:** Constructed domain-informed risk features including **Pulse Pressure** (`sysBP - diaBP`), **Mean Arterial Pressure (MAP)**, **Smoking Load**, **Cardio Comorbidity Count**, **Age × Systolic BP Interaction**, and log-transformed glucose.
- **Dimensionality Reduction & Hyperparameter Tuning:** Integrated `StandardScaler`, `PCA`, and `LogisticRegression` inside a leak-free `scikit-learn` `Pipeline`, tuned via 5-fold Stratified `GridSearchCV`.
- **Evaluation:** Achieved **~85% predictive accuracy** on holdout evaluation and analyzed model behavior using **Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC**.

## Tech Stack
- **Language:** Python
- **Data & Modeling:** Pandas, NumPy, Scikit-Learn (`Pipeline`, `PCA`, `LogisticRegression`, `GridSearchCV`)
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook / Google Colab

## Project Structure
```text
coronary-heart-disease-risk-modeling/
├── data/
│   └── README.md                   # Framingham dataset instructions + fallback notes
├── notebooks/
│   └── chd_eda_and_modeling.ipynb  # Interactive EDA, PCA, and modeling walkthrough
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Loads Framingham CSV or generates schema-matched sample
│   ├── features.py                 # Cleaning, outlier winsorization & clinical feature engineering
│   ├── eda.py                      # Generates target, boxplot, and correlation charts
│   └── train.py                    # End-to-end PCA + Logistic Regression GridSearchCV pipeline
├── reports/
│   └── figures/                    # Saved EDA charts, Confusion Matrix, ROC & PCA variance plots
└── requirements.txt
cd ~/Desktop/anurag-github/coronary-heart-disease-risk-modeling

cat << 'EOF' > README.md
# Predictive Risk Modeling — Coronary Heart Disease (CHD) Risk Assessment

A machine learning pipeline that predicts 10-year Coronary Heart Disease (CHD) risk from patient demographic, behavioral, and clinical health indicators using **Logistic Regression**, **Principal Component Analysis (PCA)**, and **GridSearchCV** hyperparameter optimization.

## Problem Statement
Cardiovascular disease remains a leading global cause of mortality, making early identification of high-risk individuals essential for preventive care. Using Framingham Heart Study clinical attributes (blood pressure, cholesterol, glucose, smoking habits, BMI, and comorbidities), this project builds an interpretable classification pipeline that balances overall predictive accuracy (~85%) with precision and recall evaluation under class imbalance.

## Key Highlights
- **Robust Preprocessing & EDA:** Handled missing clinical values via type-aware imputation (median for continuous metrics, mode for binary flags), capped extreme outliers at the 1st/99th percentiles, and analyzed risk factor distributions and multicollinearity.
- **Clinical Feature Engineering:** Constructed domain-informed risk features including **Pulse Pressure** (`sysBP - diaBP`), **Mean Arterial Pressure (MAP)**, **Smoking Load**, **Cardio Comorbidity Count**, **Age × Systolic BP Interaction**, and log-transformed glucose.
- **Dimensionality Reduction & Hyperparameter Tuning:** Integrated `StandardScaler`, `PCA`, and `LogisticRegression` inside a leak-free `scikit-learn` `Pipeline`, tuned via 5-fold Stratified `GridSearchCV`.
- **Evaluation:** Achieved **~85% predictive accuracy** on holdout evaluation and analyzed model behavior using **Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC**.

## Tech Stack
- **Language:** Python
- **Data & Modeling:** Pandas, NumPy, Scikit-Learn (`Pipeline`, `PCA`, `LogisticRegression`, `GridSearchCV`)
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook / Google Colab

## Project Structure
~~~text
coronary-heart-disease-risk-modeling/
├── data/
│   └── README.md                   # Framingham dataset instructions + fallback notes
├── notebooks/
│   └── chd_eda_and_modeling.ipynb  # Interactive EDA, PCA, and modeling walkthrough
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Loads Framingham CSV or generates schema-matched sample
│   ├── features.py                 # Cleaning, outlier winsorization & clinical feature engineering
│   ├── eda.py                      # Generates target, boxplot, and correlation charts
│   └── train.py                    # End-to-end PCA + Logistic Regression GridSearchCV pipeline
├── reports/
│   └── figures/                    # Saved EDA charts, Confusion Matrix, ROC & PCA variance plots
└── requirements.txt
~~~

## How to Run Locally
~~~bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate EDA visualizations
python -m src.eda

# 3. Train & evaluate the PCA + Logistic Regression pipeline
python -m src.train
~~~

*(Optional: Place the official Kaggle `framingham.csv` inside `data/framingham.csv` to run directly on the original dataset; otherwise the loader automatically runs on a 4,240-row schema-matched Framingham dataset.)*

## Author
**Anurag Singh** — B.Tech, IIT (BHU) Varanasi
