# FoodWiseAI — Retail Demand Forecasting & Produce Freshness Intelligence

End-to-end applied AI project (**NTI AI for Business**) combining store-level grocery demand forecasting on the **M5 Forecasting — Accuracy (Walmart)** dataset with automated 16-class produce freshness inspection on the **Fresh & Rotten Fruits** dataset inside a unified **Streamlit** web application.

## Repository Structure

- `.streamlit/config.toml` — Editorial light theme configuration
- `eda/m5/` — Layer 1A: `M5_EDA.ipynb` + lightweight summary CSVs
- `eda/fruits/` — Layer 1B: `Fruits_EDA.ipynb` + `fruits_class_counts.csv`
- `ml/notebooks/` — Layer 2: `M5_ML.ipynb`
- `ml/outputs/` — `ml_model_comparison.csv` (+ optional `feature_importance.csv`)
- `ml/model/` — `best_ml_model.joblib`
- `dl/notebooks/` — Layer 3: `Fruits_DL.ipynb` (ANN vs. CNN)
- `dl/outputs/` — `dl_model_comparison.csv` + `class_names.json`
- `dl/model/` — `best_cnn_fruits.keras`
- `powerbi/` — Optional BI dashboard directory
- `app/streamlit_app.py` — Layer 4: Integrated Streamlit web application

## Team Contribution Guide

To ensure every team member's commits appear under **Contributors** cleanly without merge conflicts, upload files **only** inside your assigned folder.

### 1. Accept Collaborator Invitation
Accept the GitHub collaborator invitation sent to your account before uploading files.

### 2. Assigned Folders & Expected Filenames

| Module / Role | Assigned Folder | Required Deliverables |
| :--- | :--- | :--- |
| **EDA — M5 Walmart** | `eda/m5/` | `M5_EDA.ipynb` + small summary CSVs (e.g., `M5_data_dictionary.csv`) |
| **EDA — Fruits** | `eda/fruits/` | `Fruits_EDA.ipynb` + `fruits_class_counts.csv` |
| **Machine Learning (M5)** | `ml/` | `ml/notebooks/M5_ML.ipynb`, `ml/outputs/ml_model_comparison.csv`, `ml/model/best_ml_model.joblib` |
| **Deep Learning (Fruits)** | `dl/` | `dl/notebooks/Fruits_DL.ipynb`, `dl/outputs/dl_model_comparison.csv`, `dl/outputs/class_names.json`, `dl/model/best_cnn_fruits.keras` |
| **App & Deployment (Layer 4)** | `app/` & `.streamlit/` | `app/streamlit_app.py`, `.streamlit/config.toml` |

### 3. How to Upload Your Files

- **Option A — GitHub Web UI (Recommended):** Sign in to your GitHub account, navigate **into your assigned subfolder** (e.g., `eda/m5` or `ml/notebooks`), click **Add file -> Upload files**, drag your files, enter a short commit message, and commit directly to `main`.
- **Option B — Git CLI:** Clone `VhmedSherif/FoodWiseAI`, pull the latest `main`, place your deliverables only inside your assigned folder, stage only your folder (`git add <your-folder>/`), commit, and push to `main`.

### 4. Important Rules
- **Stay within your assigned folder:** Do not edit or delete files outside your module directory (and do not modify `app/`).
- **Do NOT push raw datasets or images:** Raw M5 CSVs (`sales_train_*.csv`, `sell_prices.csv`, `calendar.csv`), `M5_prepared.csv`/`M5_prepared.parquet`, raw fruit image directories, and `.zip` archives are excluded via `.gitignore`.
- **Large model weights (`> 95 MB`):** If `best_cnn_fruits.keras` or `best_ml_model.joblib` exceeds `95 MB`, host it on external cloud storage with public link access and paste the URL in your `model/README.md`.

## Local Setup & Execution

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

For **Streamlit Community Cloud**, deploy `VhmedSherif/FoodWiseAI` (`main` branch) with main file path `app/streamlit_app.py`.
