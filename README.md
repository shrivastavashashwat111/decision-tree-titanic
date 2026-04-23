# Decision Tree Classifier — Titanic Survival Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A complete end-to-end machine learning project that predicts survival on the Titanic using a Decision Tree classifier, achieving **82%+ accuracy** after hyperparameter tuning with GridSearchCV.

---

## Problem Statement

Given passenger data (age, sex, ticket class, family size, etc.), predict whether a passenger survived the Titanic disaster. This is a binary classification problem commonly used to demonstrate supervised learning techniques.

---

## Live Demo

> Open the notebook directly in your browser (no installation needed):
>
> [![nbviewer](https://img.shields.io/badge/View-Notebook-blue)](https://nbviewer.org/github/shrivastavashashwat111/decision-tree-titanic/blob/main/notebook.ipynb)

---

## Results

| Metric      | Baseline (unpruned) | Tuned model |
|-------------|:-------------------:|:-----------:|
| Accuracy    | 76.5%               | **82.7%**   |
| F1 (macro)  | 0.72                | **0.82**    |
| ROC-AUC     | 0.75                | **0.87**    |
| Tree depth  | 15 (overfit)        | **4**       |

### Tree visualisation

![Decision Tree](assets/tree_visualisation.png)

*Showing top 3 levels for readability. `sex` is the root node — female passengers had a 74% survival rate vs 19% for males.*

### Feature importances

![Feature Importances](assets/feature_importance.png)

**Key finding:** `sex` is the most important predictor (Gini importance ≈ 0.42), followed by `pclass` and `fare`. This numerically confirms the historical "women and children first" evacuation policy.

### Confusion matrix & ROC curve

![Evaluation](assets/evaluation_tuned_model.png)

---

## Project Structure

```
decision-tree-titanic/
├── README.md
├── requirements.txt
├── notebook.ipynb          ← full walkthrough with commentary
├── src/
│   ├── preprocess.py       ← data loading, EDA, feature engineering
│   └── model.py            ← training, tuning, evaluation, visualisation
├── data/
│   └── titanic.csv
├── models/
│   └── best_decision_tree.pkl
└── assets/
    ├── eda_overview.png
    ├── correlation_heatmap.png
    ├── validation_curve.png
    ├── tree_visualisation.png
    ├── feature_importance.png
    └── evaluation_tuned_model.png
```

---

## Methodology

### 1. Data cleaning
- Imputed missing `age` values with the median (more robust than the mean for right-skewed data)
- Imputed missing `embarked` with mode
- Dropped `deck` (77% missing), `cabin`, and other non-informative identifiers

### 2. Feature engineering
| Feature | Description |
|---|---|
| `family_size` | `sibsp + parch + 1` — stronger signal than either alone |
| `is_alone` | Binary flag for solo passengers (lower survival) |
| `is_child` | Binary flag for passengers under 16 |

### 3. Hyperparameter tuning
GridSearchCV over:
- `max_depth`: [2, 3, 4, 5, 6, 7, 8, 10, None]
- `min_samples_split`: [2, 5, 10, 20]
- `min_samples_leaf`: [1, 2, 4, 8]
- `criterion`: [gini, entropy]
- `class_weight`: [None, balanced]

Optimised for **F1 score** (not raw accuracy) because of the class imbalance (38% survived vs 62% did not).

### 4. Validation
- 5-fold stratified cross-validation
- Separate 20% held-out test set (stratified, `random_state=42`)

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/shrivastavashashwat111/decision-tree-titanic.git
cd decision-tree-titanic

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/model.py

# Or open the notebook
jupyter notebook notebook.ipynb
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| `scikit-learn` | Decision Tree, GridSearchCV, metrics |
| `pandas` | Data loading and manipulation |
| `matplotlib` / `seaborn` | All visualisations |
| `joblib` | Model serialisation |
| `jupyter` | Interactive notebook |

---

## What I Learned

1. **Overfitting is the main risk** with Decision Trees — an unpruned tree reaches 100% training accuracy but only 76% on test data. Limiting `max_depth` to 4 closed that gap entirely.

2. **Feature engineering matters more than algorithm choice** — the engineered `family_size` and `is_child` features improved F1 by ~4 points over using raw columns.

3. **Optimise for the right metric** — tuning for F1 (not accuracy) produced a more balanced model because the classes are imbalanced. A naive majority-class predictor achieves 62% accuracy, so raw accuracy is misleading.

---

## License

MIT — free to use for any purpose.
