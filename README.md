# FoodWiseAI — NTI AI for Business End-to-End Project

A course-aligned, student-readable project combining:

1. **M5 Walmart EDA** — sales, prices, states, stores, categories, seasonality, events, and SNAP.
2. **Leakage-safe ML** — weekly item-store sales forecasting with five regressors, including XGBoost.
3. **Fruit-quality DL** — original-image EDA and ANN/CNN/optimizer comparison across 16 classes.
4. **Power BI + Streamlit** — four dashboard pages, small CSV exports, interactive forecasting, and CNN image prediction.

The code favors short notebooks and standard course libraries over framework boilerplate. See `COURSE_ALIGNMENT.md` for the requirement-by-requirement mapping.

## Important execution status

- Raw data is **not included** and was **not downloaded locally**. The notebooks locate and read it from mounted Google Drive in Colab.
- This environment has no direct Colab runtime connection. The notebooks are run-ready; real tables, charts, metrics, and weights are produced when you run them in Colab.
- Local validation uses separate synthetic smoke fixtures only. These are not real M5/fruit results and are not included as project outputs.
- The Power BI delivery is a four-page build specification plus DAX and CSV schemas. Creating a `.pbix` requires Power BI Desktop; no real dashboard performance is claimed without running the notebooks.

## Repository structure

```text
nti_ai_business_project/
├── app.py                         # Streamlit application
├── requirements.txt
├── .gitignore
├── COURSE_ALIGNMENT.md
├── VALIDATION.md                   # Static and synthetic integration-check scope
├── notebooks/
│   ├── 01_EDA_M5.ipynb
│   ├── 02_EDA_Fruits.ipynb
│   ├── 03_ML_M5.ipynb
│   └── 04_DL_Fruits.ipynb
├── data/README.md                 # Drive layout and dataset attribution
├── outputs/
│   ├── eda/                       # Small Power BI/Streamlit CSVs and charts
│   ├── ml/
│   └── dl/
├── artifacts/                     # Local model files; heavy weights ignored by Git
├── powerbi/
│   ├── dashboard_guide.md         # Exactly four pages
│   └── measures.dax
└── scripts/validate_project.py    # Static project/notebook checks
```

## 1. Run the notebooks in Google Colab

1. Clone or upload this project to Colab at **`/content/nti_ai_business_project`**. For example, after creating your GitHub repository:

   ```python
   !git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git /content/nti_ai_business_project
   ```

2. Open `notebooks/01_EDA_M5.ipynb` in Colab and run cells top to bottom. The mount cell searches `/content/drive` for the raw filenames.
3. If the files are not visible, open the supplied Drive folder, choose **Organize → Add shortcut → My Drive**, and rerun the cell. The inspected Drive path is `FoodWiseAI/data/raw`.
4. Run the remaining notebooks in order:
   - `02_EDA_Fruits.ipynb`
   - `03_ML_M5.ipynb`
   - `04_DL_Fruits.ipynb` — select a GPU runtime for faster training.
5. Each code cell is preceded by a short markdown explanation of **what** it does and **why**.
6. The notebooks write small CSVs/PNGs under `outputs/` and model files under `artifacts/` in the Colab project copy. Copy the small outputs back to your local repository. Download the heavy artifacts locally for Streamlit, but do not push them.

### Notebook controls

- M5 EDA/ML: `ITEMS_PER_STORE_CATEGORY = 2` gives 60 representative item-store series across all stores and categories. Reduce it to `1` for a faster run or increase it for a broader sample.
- ML: `TEST_WEEKS = 12` defines the chronological holdout. Grid sizes are deliberately small.
- DL: `IMG_SIZE = (96, 96)`, `EPOCHS = 12`, and `BATCH_SIZE = 32` keep the comparison manageable. Early Stopping restores the best validation weights.

## 2. Run Streamlit locally

Python 3.10/3.11 is recommended for the broadest TensorFlow compatibility.

```bash
cd nti_ai_business_project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app has four sections:

- **EDA:** M5 KPIs/charts and fruit class/dimension summaries.
- **ML Forecast:** model metrics, actual versus predicted, feature importance, highest-error products, and interactive what-if prediction with the CV-selected pipeline.
- **Fruit Quality DL:** ANN/CNN/optimizer metrics, confusion/misclassification summaries, and image upload using the validation-selected CNN.
- **Power BI Insights:** business questions and current KPI summaries for exactly four pages.

Missing exports or weights produce setup instructions rather than fake results. After running the notebooks, place files in the same `outputs/` and `artifacts/` folders shown above.

## 3. Build the four-page Power BI report

1. Open Power BI Desktop and import the small CSVs from `outputs/eda`, `outputs/ml`, and `outputs/dl`, including `outputs/dl/scenario_assumptions.csv` when generated.
2. Use the table names and column types in `outputs/README.md`.
3. Create measures from `powerbi/measures.dax`.
4. Build exactly the four pages in `powerbi/dashboard_guide.md`.
5. Replace the illustrative scenario assumptions with real operating values before discussing waste savings.

## Publish to GitHub

The Arena GitHub connector is not offered in this environment, so no remote push has been claimed. After creating an empty GitHub repository, run these commands from the project folder with your own authenticated Git session:

```bash
git init
git add .
git commit -m "Add NTI AI business end-to-end project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Do not commit raw data, ZIPs, `.env` files, Streamlit secrets, or heavy model weights; `.gitignore` already excludes them.

## Data sources and reference

- Drive folder: https://drive.google.com/drive/folders/1lYcUzUw8lhyCY_KZDY6BsOT7XjDTSFFc
- M5 Forecasting — Accuracy: https://www.kaggle.com/competitions/m5-forecasting-accuracy
- Fresh and Rotten Fruits, Mendeley V1: https://doi.org/10.17632/bdd69gyhv8.1
- Code-style/repository reference: https://github.com/VhmedSherif/used-truck-market-valuation

## Limitations

- Representative-sample findings are labeled and should not be confused with full-population estimates.
- ML predicts one-step-ahead weekly units using causal lag history; it is not a recursive long-horizon forecast.
- Price, event, and SNAP plots show associations, not proven causation.
- The fruit model recognizes the dataset's visual classes only; it does not determine food safety or edibility.
- Waste-reduction figures are what-if scenarios, not measured savings, until validated with real assumptions and a controlled pilot.
