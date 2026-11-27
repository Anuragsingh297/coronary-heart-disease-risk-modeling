"""Exploratory Data Analysis script generating key clinical visual summaries."""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_dataset
from src.features import preprocess_and_engineer_features

FIGURES_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


def run_eda() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_dataset()
    df = preprocess_and_engineer_features(raw_df)

    sns.set_theme(style="whitegrid")

    # 1. Target Class Distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="TenYearCHD", data=df, hue="TenYearCHD", legend=False, palette="Set2")
    ax.set_title("10-Year Coronary Heart Disease Target Distribution")
    ax.set_xlabel("TenYearCHD (0 = No Risk, 1 = At Risk)")
    ax.set_ylabel("Patient Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "target_distribution.png", dpi=150)
    plt.close()

    # 2. Age & Systolic BP Distribution by CHD Outcome
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(x="TenYearCHD", y="age", data=df, ax=axes[0], hue="TenYearCHD", legend=False, palette="coolwarm")
    axes[0].set_title("Age vs. 10-Year CHD Risk")
    sns.boxplot(x="TenYearCHD", y="sysBP", data=df, ax=axes[1], hue="TenYearCHD", legend=False, palette="coolwarm")
    axes[1].set_title("Systolic BP vs. 10-Year CHD Risk")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clinical_risk_boxplots.png", dpi=150)
    plt.close()

    # 3. Correlation Heatmap
    plt.figure(figsize=(13, 10))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, cmap="RdBu_r", center=0, linewidths=0.4, fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"EDA plots saved to {FIGURES_DIR}")


if __name__ == "__main__":
    run_eda()
