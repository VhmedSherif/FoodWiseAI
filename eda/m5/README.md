# Layer 1A — M5 Walmart Demand EDA (`eda/m5/`)

Dedicated directory for **Exploratory Data Analysis** on the **M5 Forecasting — Accuracy (Walmart)** dataset.

## Expected Deliverables
- `M5_EDA.ipynb` — Executed Jupyter notebook with visible outputs and charts.
- Lightweight summary CSVs (e.g., `M5_data_dictionary.csv`, state/category/SNAP summaries).

## Do Not Upload
- Raw M5 CSV files (`sales_train_validation.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`, `calendar.csv`).
- Heavy intermediate tables (`M5_prepared.csv`, `M5_prepared.parquet`) or `.zip` archives.

## How to Upload Your Files (`eda/m5/` Only)

### Option 1 — Using Git CLI (Terminal / VS Code)
```bash
# 1. Clone the repository (copy the HTTPS URL from the green "<> Code" button, or use GitHub CLI)
gh repo clone VhmedSherif/FoodWiseAI
cd FoodWiseAI

# 2. Sync latest changes
git pull origin main

# 3. Place M5_EDA.ipynb and small summary CSVs inside eda/m5/, then stage ONLY eda/m5/
git add eda/m5/
git status
git commit -m "Add M5 EDA notebook and summary CSVs"
git push origin main
```

### Option 2 — Using GitHub Web UI
1. Sign in to your GitHub Collaborator account and open the `eda/m5` folder.
2. Click **Add file -> Upload files**, drag `M5_EDA.ipynb` and your summary CSVs, write a short commit message, and click **Commit changes** on `main`.
