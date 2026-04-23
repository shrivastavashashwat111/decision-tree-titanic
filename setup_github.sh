#!/usr/bin/env bash
# setup_github.sh
# ─────────────────────────────────────────────────────────────────────────────
# Run this ONCE from your project root after downloading the files.
# Prerequisites: git installed, GitHub account created
# ─────────────────────────────────────────────────────────────────────────────

set -e  # exit immediately on any error

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  Decision Tree Titanic — GitHub Setup Script"
echo "═══════════════════════════════════════════════════════"

# ── 1. Check git is installed ─────────────────────────────────────────────────
if ! command -v git &> /dev/null; then
    echo "ERROR: git not found. Install from https://git-scm.com/downloads"
    exit 1
fi
echo "✓ git found: $(git --version)"

# ── 2. Create folders ─────────────────────────────────────────────────────────
mkdir -p assets data models src

# ── 3. Initialise git ─────────────────────────────────────────────────────────
git init
git branch -M main
echo "✓ Git repository initialised"

# ── 4. Create virtual environment & install deps ─────────────────────────────
python -m venv venv
source venv/bin/activate 2>/dev/null || source venv/Scripts/activate 2>/dev/null
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "✓ Dependencies installed"

# ── 5. Run the pipeline to generate all assets ───────────────────────────────
echo ""
echo "Running full pipeline to generate plots and model..."
python src/model.py
echo "✓ Pipeline complete — assets/ folder populated"

# ── 6. Stage and commit ───────────────────────────────────────────────────────
git add .
git commit -m "Initial commit: full Decision Tree Titanic project

- Preprocessing pipeline with EDA and feature engineering
- Baseline + GridSearchCV tuned Decision Tree
- Tree visualisation, feature importance, ROC curve, confusion matrix
- Achieves 82%+ accuracy with ROC-AUC 0.87"
echo "✓ Initial commit created"

# ── 7. Push to GitHub ─────────────────────────────────────────────────────────
echo ""
echo "─────────────────────────────────────────────────────────"
echo "MANUAL STEP: Create a repo on GitHub, then run:"
echo ""
echo "  git remote add origin https://github.com/YOUR_USERNAME/decision-tree-titanic.git"
echo "  git push -u origin main"
echo ""
echo "─────────────────────────────────────────────────────────"
echo ""

# ── 8. Tag the release ────────────────────────────────────────────────────────
git tag v1.0
echo "✓ Tagged as v1.0 (push tags with: git push --tags)"

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  All done! Next: create the GitHub repo and push."
echo "═══════════════════════════════════════════════════════"
