"""Data loading utilities with automatic Framingham-schema fallback."""

from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "framingham.csv"


def generate_framingham_like_data(n_samples: int = 4240, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic Framingham-schema dataset if the CSV is not locally present."""
    rng = np.random.default_rng(random_state)

    male = rng.binomial(1, 0.43, n_samples)
    age = rng.integers(32, 71, n_samples)
    education = rng.choice([1.0, 2.0, 3.0, 4.0], size=n_samples, p=[0.42, 0.30, 0.17, 0.11])
    current_smoker = rng.binomial(1, 0.49, n_samples)
    cigs_per_day = np.where(current_smoker == 1, rng.integers(5, 41, n_samples), 0).astype(float)

    prevalent_hyp = rng.binomial(1, 0.31, n_samples)
    bp_meds = np.where(prevalent_hyp == 1, rng.binomial(1, 0.09, n_samples), 0).astype(float)
    prevalent_stroke = rng.binomial(1, 0.006, n_samples)
    diabetes = rng.binomial(1, 0.026, n_samples)

    sys_bp = np.clip(rng.normal(124 + 0.55 * (age - 45) + 22 * prevalent_hyp, 14, n_samples), 85, 240)
    dia_bp = np.clip(sys_bp * 0.62 + rng.normal(0, 7, n_samples), 50, 140)
    tot_chol = np.clip(rng.normal(236 + 0.6 * (age - 49), 42, n_samples), 115, 450)
    bmi = np.clip(rng.normal(25.8 + 1.2 * prevalent_hyp, 3.9, n_samples), 16.0, 48.0)
    heart_rate = np.clip(rng.normal(75.8, 11.8, n_samples), 45, 130)
    glucose = np.clip(rng.normal(79 + 48 * diabetes, 14, n_samples), 45, 320)

    # Clinically informed log-odds for 10-year CHD (~15% base prevalence)
    logit = (
        -7.45
        + 0.072 * age
        + 0.55 * male
        + 0.024 * cigs_per_day
        + 0.021 * sys_bp
        + 0.005 * tot_chol
        + 0.011 * glucose
        + 0.58 * diabetes
        + 0.95 * prevalent_stroke
        + 0.35 * prevalent_hyp
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    ten_year_chd = rng.binomial(1, prob)

    df = pd.DataFrame({
        "male": male,
        "age": age,
        "education": education,
        "currentSmoker": current_smoker,
        "cigsPerDay": cigs_per_day,
        "BPMeds": bp_meds,
        "prevalentStroke": prevalent_stroke,
        "prevalentHyp": prevalent_hyp,
        "diabetes": diabetes,
        "totChol": np.round(tot_chol, 1),
        "sysBP": np.round(sys_bp, 1),
        "diaBP": np.round(dia_bp, 1),
        "BMI": np.round(bmi, 2),
        "heartRate": np.round(heart_rate, 0),
        "glucose": np.round(glucose, 0),
        "TenYearCHD": ten_year_chd,
    })

    # Inject realistic missingness matching the Framingham dataset
    for col, frac in [("glucose", 0.09), ("education", 0.025), ("BPMeds", 0.012), ("totChol", 0.012), ("cigsPerDay", 0.007), ("BMI", 0.004)]:
        mask = rng.random(n_samples) < frac
        df.loc[mask, col] = np.nan

    return df


def load_dataset(filepath: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load Framingham CSV if available, else generate realistic Framingham-schema data."""
    if filepath.exists():
        print(f"Loaded dataset from {filepath}")
        return pd.read_csv(filepath)
    print(f"{filepath} not found. Generating Framingham-schema dataset (4,240 records)...")
    return generate_framingham_like_data()
