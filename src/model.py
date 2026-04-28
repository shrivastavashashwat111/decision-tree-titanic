"""
model.py
--------
Decision Tree training, hyperparameter tuning, evaluation,
tree visualisation, and feature importance plotting.
Run as a script for a full end-to-end run.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree
from sklearn.model_selection import (
    train_test_split, GridSearchCV, cross_val_score, validation_curve
)
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc, RocCurveDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# Local import
import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_titanic, data_quality_report, plot_eda, engineer_features, split_features_target

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# 1. BASELINE MODEL
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline(X_train, y_train) -> DecisionTreeClassifier:
    """Train a fully-grown (untuned) Decision Tree as a baseline."""
    baseline = DecisionTreeClassifier(random_state=RANDOM_STATE)
    baseline.fit(X_train, y_train)
    print(f"Baseline tree depth: {baseline.get_depth()}")
    print(f"Baseline leaf nodes: {baseline.get_n_leaves()}")
    return baseline


# ─────────────────────────────────────────────────────────────────────────────
# 2. HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────

def tune_model(X_train, y_train) -> GridSearchCV:
    """
    GridSearchCV over key Decision Tree hyperparameters.
    Returns the fitted GridSearchCV object (best_estimator_ is the winner).
    """
    param_grid = {
        "max_depth":         [2, 3, 4, 5, 6, 7, 8, 10, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf":  [1, 2, 4, 8],
        "criterion":         ["gini", "entropy"],
        "class_weight":      [None, "balanced"],
    }

    grid_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=5,
        scoring="f1",          # optimise for F1 — better for imbalanced classes
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    print("\n── Best hyperparameters ─────────────────────────────")
    for k, v in grid_search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"  Best CV F1: {grid_search.best_score_:.4f}")
    return grid_search


# ─────────────────────────────────────────────────────────────────────────────
# 3. VALIDATION CURVE (depth vs accuracy)
# ─────────────────────────────────────────────────────────────────────────────

def plot_validation_curve(X_train, y_train):
    """
    Plot how training and CV accuracy change with tree depth.
    This visually demonstrates the bias-variance trade-off.
    """
    depths = range(1, 16)
    train_scores, val_scores = validation_curve(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        X_train, y_train,
        param_name="max_depth",
        param_range=depths,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(depths, train_mean, "o-", color="#E07B6A", label="Training accuracy")
    ax.fill_between(depths, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#E07B6A")
    ax.plot(depths, val_mean, "o-", color="#6AB5E0", label="CV accuracy (5-fold)")
    ax.fill_between(depths, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#6AB5E0")
    ax.axvline(depths[np.argmax(val_mean)], linestyle="--", color="gray", alpha=0.7,
               label=f"Best depth = {depths[np.argmax(val_mean)]}")
    ax.set_xlabel("max_depth", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Validation curve — bias/variance trade-off", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "validation_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, label: str = "Model") -> dict:
    """
    Full evaluation: accuracy, classification report, confusion matrix, ROC-AUC.
    Returns a dict of key metrics.
    """
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"\n── {label} — Test Results ──────────────────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))

    # ── Confusion matrix plot ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Died", "Survived"],
        colorbar=False, ax=axes[0], cmap="Blues"
    )
    axes[0].set_title(f"Confusion matrix — {label}", fontweight="bold")

    # ── ROC curve ────────────────────────────────────────────────────────────
    axes[1].plot(fpr, tpr, color="#6AB5E0", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random classifier")
    axes[1].fill_between(fpr, tpr, alpha=0.08, color="#6AB5E0")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title(f"ROC curve — {label}", fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    safe_label = label.lower().replace(" ", "_")
    path = os.path.join(ASSETS_DIR, f"evaluation_{safe_label}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {path}")

    return {"accuracy": acc, "roc_auc": roc_auc}


# ─────────────────────────────────────────────────────────────────────────────
# 5. TREE VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_tree_visual(model, feature_names, class_names=None, max_depth: int = 3):
    """
    Plot the decision tree using matplotlib (no Graphviz binary needed).
    Uses max_depth=3 for readability even if the model is deeper.
    """
    if class_names is None:
        class_names = ["Died", "Survived"]

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        max_depth=max_depth,
        ax=ax,
        fontsize=9,
        impurity=True,
        precision=3,
    )
    ax.set_title(
        f"Decision Tree (showing depth ≤ {max_depth} for readability)",
        fontsize=14, fontweight="bold", pad=16
    )
    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "tree_visualisation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names):
    """
    Horizontal bar chart of feature importances.
    Includes Gini-based importance values as text labels.
    """
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances[importances > 0].sort_values()

    fig, ax = plt.subplots(figsize=(8, max(4, len(importances) * 0.45)))
    colors = ["#6AB5E0" if v < importances.max() else "#E07B6A" for v in importances]
    bars = ax.barh(importances.index, importances.values, color=colors, edgecolor="white")

    for bar, val in zip(bars, importances.values):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left", fontsize=9)

    ax.set_xlabel("Gini importance", fontsize=11)
    ax.set_title("Feature importances — Decision Tree", fontsize=13, fontweight="bold")
    top_patch = mpatches.Patch(color="#E07B6A", label="Most important feature")
    ax.legend(handles=[top_patch], loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, importances.max() + 0.08)
    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {path}")

    # Print insight
    top = importances.idxmax()
    print(f"\nKey insight: '{top}' is the most important feature "
          f"(importance = {importances.max():.3f}). "
          "This confirms historical accounts of 'women and children first'."
          if "sex" in top or "child" in top
          else f"\nTop feature: '{top}' (importance = {importances.max():.3f})")

    return importances


# ─────────────────────────────────────────────────────────────────────────────
# 7. COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────

def comparison_table(baseline_metrics: dict, tuned_metrics: dict):
    """Print a markdown-formatted comparison table."""
    print("\n── Model Comparison ─────────────────────────────────────")
    print(f"{'Metric':<12} | {'Baseline':>10} | {'Tuned':>10} | {'Delta':>10}")
    print("-" * 50)
    for key in baseline_metrics:
        base = baseline_metrics[key]
        tuned = tuned_metrics[key]
        delta = tuned - base
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
        print(f"{key:<12} | {base:>10.4f} | {tuned:>10.4f} | {arrow} {abs(delta):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. SAVE MODEL
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, filename: str = "best_decision_tree.pkl"):
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    print(f"\nModel saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — full end-to-end pipeline
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Titanic Decision Tree — Full Pipeline")
    print("=" * 60)

    # 1. Load & inspect
    df_raw = load_titanic()
    data_quality_report(df_raw)

    # 2. EDA plots
    plot_eda(df_raw)

    # 3. Feature engineering
    df_clean = engineer_features(df_raw)
    X, y = split_features_target(df_clean)

    # 4. Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain: {X_train.shape}  |  Test: {X_test.shape}")

    # 5. Baseline
    print("\n── Training baseline model ──────────────────────────────")
    baseline = train_baseline(X_train, y_train)
    baseline_metrics = evaluate(baseline, X_test, y_test, label="Baseline")

    # 6. Validation curve
    plot_validation_curve(X_train, y_train)

    # 7. Hyperparameter tuning
    print("\n── Hyperparameter tuning (GridSearchCV) ─────────────────")
    grid = tune_model(X_train, y_train)
    best_model = grid.best_estimator_

    # 8. Evaluate tuned model
    tuned_metrics = evaluate(best_model, X_test, y_test, label="Tuned model")

    # 9. Cross-validation score on full training set
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"\n5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 10. Tree visualisation
    plot_tree_visual(best_model, feature_names=list(X.columns))

    # 11. Feature importance
    importances = plot_feature_importance(best_model, feature_names=list(X.columns))

    # 12. Comparison
    comparison_table(baseline_metrics, tuned_metrics)

    # 13. Save
    save_model(best_model)

    print("\n" + "=" * 60)
    print("  Pipeline complete. All plots saved to assets/")
    print("=" * 60)
