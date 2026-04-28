"""
preprocess.py
-------------
All data loading, cleaning, and feature engineering for the Titanic dataset.
Designed to be importable from both the notebook and model.py.
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ── Output directory for saved plots ─────────────────────────────────────────
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_titanic() -> pd.DataFrame:
    """
    Load Titanic dataset.
    Falls back to seaborn's built-in copy if local CSV not found.
    """
    local_path = os.path.join(os.path.dirname(__file__), "..", "data", "titanic.csv")
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
    else:
        df = sns.load_dataset("titanic")
    print(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA QUALITY CHECKS
# ─────────────────────────────────────────────────────────────────────────────

def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Print and return a summary of missing values and data types."""
    report = pd.DataFrame({
        "dtype":    df.dtypes,
        "null_count": df.isnull().sum(),
        "null_pct":   (df.isnull().mean() * 100).round(2),
        "unique":   df.nunique(),
    })
    print("\n── Data Quality Report ──────────────────────────────")
    print(report.to_string())
    print(f"\nClass balance (survived):\n{df['survived'].value_counts(normalize=True).round(3)}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# 3. EDA PLOTS  (saved to assets/)
# ─────────────────────────────────────────────────────────────────────────────

def plot_eda(df: pd.DataFrame):
    """Generate and save all EDA plots."""

    # ── 3a. Survival rate by sex ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Titanic — Exploratory Data Analysis", fontsize=14, fontweight="bold")

    sns.barplot(data=df, x="sex", y="survived", ax=axes[0], palette="Set2",
                estimator=np.mean, errorbar=None)
    axes[0].set_title("Survival rate by sex")
    axes[0].set_ylabel("Survival rate")
    axes[0].set_ylim(0, 1)
    for bar in axes[0].patches:
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.02,
                     f"{bar.get_height():.0%}", ha="center", fontsize=10)

    # ── 3b. Age distribution by survival ─────────────────────────────────────
    df[df["survived"] == 0]["age"].dropna().plot.hist(
        ax=axes[1], alpha=0.6, bins=30, color="#E07B6A", label="Died")
    df[df["survived"] == 1]["age"].dropna().plot.hist(
        ax=axes[1], alpha=0.6, bins=30, color="#6AB5E0", label="Survived")
    axes[1].set_title("Age distribution by survival")
    axes[1].set_xlabel("Age")
    axes[1].legend()

    # ── 3c. Survival by passenger class ──────────────────────────────────────
    sns.barplot(data=df, x="pclass", y="survived", ax=axes[2], palette="coolwarm_r",
                estimator=np.mean, errorbar=None)
    axes[2].set_title("Survival rate by passenger class")
    axes[2].set_ylabel("Survival rate")
    axes[2].set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "eda_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {path}")

    # ── 3d. Correlation heatmap ───────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number]).drop(
        columns=["adult_male"], errors="ignore")
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax2, linewidths=0.5)
    ax2.set_title("Feature correlation matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path2 = os.path.join(ASSETS_DIR, "correlation_heatmap.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {path2}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE ENGINEERING & CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    All feature engineering steps in one place.
    Returns a clean DataFrame ready for train/test split.
    """
    df = df.copy()

    # Drop columns with too many nulls or no predictive value
    drop_cols = ["deck", "embark_town", "alive", "who", "adult_male",
                 "alone", "class", "name"] if "name" in df.columns else \
                ["deck", "embark_town", "alive", "who", "adult_male", "alone", "class"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Impute missing Age with median (more robust than mean)
    df["age"].fillna(df["age"].median(), inplace=True)

    # Impute missing Embarked with mode
    df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)

    # New feature: family size (stronger signal than sibsp/parch alone)
    df["family_size"] = df["sibsp"] + df["parch"] + 1

    # New feature: is alone (binary)
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    # New feature: age bucket (child = higher survival rate)
    df["is_child"] = (df["age"] < 16).astype(int)

    # Encode sex
    df["sex"] = df["sex"].map({"male": 0, "female": 1})

    # One-hot encode embarked
    df = pd.get_dummies(df, columns=["embarked"], drop_first=True)

    # Ensure all boolean columns are int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    print(f"\nAfter feature engineering: {df.shape[1]} features")
    print("Features:", list(df.columns))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def split_features_target(df: pd.DataFrame, target: str = "survived"):
    """Return X, y ready for model training."""
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


if __name__ == "__main__":
    df_raw = load_titanic()
    data_quality_report(df_raw)
    plot_eda(df_raw)
    df_clean = engineer_features(df_raw)
    X, y = split_features_target(df_clean)
    print(f"\nX shape: {X.shape}  |  y shape: {y.shape}")
    print("Ready for modelling.")
