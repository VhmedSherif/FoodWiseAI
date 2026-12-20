# Layer 3 — Fruit Freshness Deep Learning (`dl/`)

Dedicated directory for **Deep Learning (ANN vs. CNN — Fruit Freshness)** organized into three subfolders:
- `dl/notebooks/` — Executed training notebook (`Fruits_DL.ipynb`).
- `dl/outputs/` — Evaluation summary (`dl_model_comparison.csv`), ordered label list (`class_names.json`), and optional `per_class_metrics.csv`.
- `dl/model/` — Trained CNN weights (`best_cnn_fruits.keras`).

## Do Not Upload
- Raw fruit image directories or `.zip` archives. (If `best_cnn_fruits.keras` exceeds `95 MB`, host it on cloud storage and paste the link in `dl/model/README.md`).

## How to Upload Your Files (`dl/` Only)

### Option 1 — Using Git CLI (Terminal / VS Code)
```bash
# 1. Clone the repository (copy the HTTPS URL from the green "<> Code" button, or use GitHub CLI)
gh repo clone VhmedSherif/FoodWiseAI
cd FoodWiseAI

# 2. Sync latest changes
git pull origin main

# 3. Place files into dl/notebooks/, dl/outputs/, and dl/model/, then stage ONLY dl/
git add dl/
git status
git commit -m "Add Fruits DL notebook, evaluation metrics, class names, and CNN model"
git push origin main
```

### Option 2 — Using GitHub Web UI
1. Sign in to your GitHub Collaborator account and open each subfolder (`dl/notebooks`, `dl/outputs`, `dl/model`).
2. Inside each subfolder, click **Add file -> Upload files**, drag the corresponding deliverable, and click **Commit changes** on `main`.
