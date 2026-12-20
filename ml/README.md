# Layer 2 — M5 Demand Forecasting Machine Learning (`ml/`)

Dedicated directory for **Machine Learning (M5 Demand Forecasting)** organized into three subfolders:
- `ml/notebooks/` — Executed training notebook (`M5_ML.ipynb`).
- `ml/outputs/` — Model benchmark metrics (`ml_model_comparison.csv`) and optional `feature_importance.csv`.
- `ml/model/` — Serialized best forecasting pipeline (`best_ml_model.joblib`).

## Do Not Upload
- Raw M5 CSVs, `M5_prepared.csv`, `M5_prepared.parquet`, or `.zip` files. (If `best_ml_model.joblib` exceeds `95 MB`, host it on cloud storage and paste the link in `ml/model/README.md`).

## How to Upload Your Files (`ml/` Only)

### Option 1 — Using Git CLI (Terminal / VS Code)
```bash
# 1. Clone the repository (copy the HTTPS URL from the green "<> Code" button, or use GitHub CLI)
gh repo clone VhmedSherif/FoodWiseAI
cd FoodWiseAI

# 2. Sync latest changes
git pull origin main

# 3. Place files into ml/notebooks/, ml/outputs/, and ml/model/, then stage ONLY ml/
git add ml/
git status
git commit -m "Add M5 ML notebook, comparison metrics, and trained model"
git push origin main
```

### Option 2 — Using GitHub Web UI
1. Sign in to your GitHub Collaborator account and open each subfolder (`ml/notebooks`, `ml/outputs`, `ml/model`).
2. Inside each subfolder, click **Add file -> Upload files**, drag the corresponding deliverable, and click **Commit changes** on `main`.
