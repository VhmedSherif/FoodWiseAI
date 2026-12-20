# Layer 1B — Fresh & Rotten Fruits EDA (`eda/fruits/`)

Dedicated directory for **Exploratory Data Analysis** on the **Fresh & Rotten Fruits** image dataset.

## Expected Deliverables
- `Fruits_EDA.ipynb` — Executed Jupyter notebook analyzing class balance, image dimensions, and RGB distributions.
- `fruits_class_counts.csv` — Summary table of class counts (`class_name`, `count`, `condition`, `fruit`).

## Do Not Upload
- Raw image directories (`Original Image/`, `Augmented Image/`), individual raw dataset photos, or `.zip` archives.

## How to Upload Your Files (`eda/fruits/` Only)

### Option 1 — Using Git CLI (Terminal / VS Code)
```bash
# 1. Clone the repository (copy the HTTPS URL from the green "<> Code" button, or use GitHub CLI)
gh repo clone VhmedSherif/FoodWiseAI
cd FoodWiseAI

# 2. Sync latest changes
git pull origin main

# 3. Place Fruits_EDA.ipynb and fruits_class_counts.csv inside eda/fruits/, then stage ONLY eda/fruits/
git add eda/fruits/
git status
git commit -m "Add Fruits EDA notebook and class counts CSV"
git push origin main
```

### Option 2 — Using GitHub Web UI
1. Sign in to your GitHub Collaborator account and open the `eda/fruits` folder.
2. Click **Add file -> Upload files**, drag `Fruits_EDA.ipynb` and `fruits_class_counts.csv`, write a short commit message, and click **Commit changes** on `main`.
