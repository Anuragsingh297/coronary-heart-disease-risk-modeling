"""Train and evaluate Logistic Regression with PCA and GridSearchCV."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_dataset
from src.features import preprocess_and_engineer_features

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def train_and_evaluate() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset()
    df = preprocess_and_engineer_features(raw_df)

    X = df.drop(columns=["TenYearCHD"])
    y = df["TenYearCHD"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(random_state=42)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    param_grid = {
        "pca__n_components": [0.85, 0.90, 0.95, 10, 14],
        "clf__C": [0.01, 0.1, 1.0, 5.0, 10.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs", "liblinear"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "best_params": grid.best_params_,
        "cv_best_roc_auc": round(float(grid.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "test_precision_weighted": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "test_recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "test_f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pca_components_selected": int(best_model.named_steps["pca"].n_components_),
    }

    print("\nBest Hyperparameters:", metrics["best_params"])
    print(f"Test Accuracy : {metrics['test_accuracy'] * 100:.2f}%")
    print(f"Test ROC-AUC  : {metrics['test_roc_auc']:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No CHD", "CHD Risk"], yticklabels=["No CHD", "CHD Risk"])
    plt.title("Confusion Matrix — Logistic Regression (PCA + GridSearchCV)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 4.5))
    plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {metrics['test_roc_auc']:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — 10-Year CHD Risk Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # PCA Cumulative Explained Variance Plot
    pca_step = best_model.named_steps["pca"]
    cum_var = np.cumsum(pca_step.explained_variance_ratio_)
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o", linewidth=2)
    plt.axhline(y=0.90, color="r", linestyle="--", label="90% Variance Threshold")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance Ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pca_explained_variance.png", dpi=150)
    plt.close()

    print(f"Saved metrics and evaluation plots to {REPORTS_DIR}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
