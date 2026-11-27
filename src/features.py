"""Data cleaning, imputation, outlier handling, and clinical feature engineering."""

import numpy as np
import pandas as pd


def preprocess_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, cap extreme outliers, and add domain features."""
    data = df.copy()

    # Drop non-clinical demographic column if present
    if "education" in data.columns:
        data = data.drop(columns=["education"])

    # Separate binary and continuous columns for appropriate imputation
    binary_cols = ["BPMeds", "currentSmoker", "prevalentStroke", "prevalentHyp", "diabetes", "male"]
    for col in binary_cols:
        if col in data.columns and data[col].isna().any():
            data[col] = data[col].fillna(data[col].mode()[0])

    numeric_cols = [c for c in data.columns if c not in binary_cols + ["TenYearCHD"]]
    for col in numeric_cols:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    # Winsorize extreme continuous outliers at 1st and 99th percentiles
    for col in ["totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"]:
        if col in data.columns:
            low, high = data[col].quantile([0.01, 0.99])
            data[col] = data[col].clip(lower=low, upper=high)

    # Clinical Feature Engineering
    data["pulse_pressure"] = data["sysBP"] - data["diaBP"]
    data["mean_arterial_pressure"] = data["diaBP"] + (data["pulse_pressure"] / 3.0)
    data["smoking_load"] = data["currentSmoker"] * data["cigsPerDay"]
    data["cardio_comorbidity_count"] = (
        data["prevalentHyp"] + data["diabetes"] + data["prevalentStroke"]
    )
    data["age_sysbp_index"] = (data["age"] * data["sysBP"]) / 100.0
    data["log_glucose"] = np.log1p(data["glucose"])

    return data
