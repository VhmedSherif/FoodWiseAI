# FoodWiseAI — Retail Demand Forecasting & 16-Class Produce Freshness Intelligence

[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-C96442?logo=streamlit&logoColor=white)](https://foodwise-ai-vhmed.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Demand%20ML-LightGBM%20Champion%20%7C%200.701%20R%C2%B2-0F3B2E)
![CLIP ViT-B/32](https://img.shields.io/badge/Vision%20DL-CLIP%20ViT--B%2F32%20%7C%2098.54%25%20Accuracy-788C5D)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-5--Model%20TimeSeriesSplit%20GridSearchCV-F7931E?logo=scikit-learn&logoColor=white)

**Live Deployed Application:** [https://foodwise-ai-vhmed.streamlit.app/](https://foodwise-ai-vhmed.streamlit.app/)

## 1. Project Overview & Business Objective

Grocery retailers lose billions annually to two coupled operational failures in perishable food management: **over-ordering ahead of quiet mid-week windows** (driving unsold buffer spoilage) and **manual receiving/shelf inspection bottlenecks** (allowing deteriorating produce to enter full-price display or cross-contaminate adjacent stock).

**FoodWiseAI** unifies store-level demand replenishment, interactive retail business intelligence, and automated produce quality screening inside a single **Streamlit** decision platform:

1. **Interactive Retail BI & Overstock Exposure Analytics (`14,370` M5 `FOODS` SKUs)**: Cross-filtering executive dashboard analyzing trailing-year Walmart M5 demand across `10` stores (`CA`, `TX`, `WI`) and `3` anonymized food departments (`FOODS_1`, `FOODS_2`, `FOODS_3`), surfacing intermittent zero-sale rates (`51.6%`), mid-week overstock concentration (`49.3%`), regional `SNAP` demand lifts, and calendar shocks.
2. **Store-Item Demand Forecasting (`M5 Walmart Forecasting — Accuracy`)**: Benchmarks **5 dedicated `Pipeline` + `GridSearchCV` (`TimeSeriesSplit`) regressors** using strictly past-only demand lags (`lag_7`, `lag_28`), rolling velocities (`rolling_mean_7`, `rolling_mean_28`), item sell prices, weekend indicators, and state `SNAP` schedules.
3. **Automated Produce Freshness, Zero-Shot `OOD` Safety Gate & Batch `P&L` Engine (`16` Classes)**: Benchmarks **4 neural & transformer architectures** (`Baseline ANN`, `Custom 3-Block CNN`, `MobileNetV2 Transfer Learning`, and `CLIP ViT-B/32 + Logistic Regression`) across **8 fruit species × Fresh vs. Rotten**, paired with a **zero-retraining 38-concept `CLIP` Out-of-Distribution (`OOD`) abstention gate** and an **ML-linked commercial P&L simulator** (`Hold Full Price`, `Smart Flash Markdown`, or `Reject / Claim Supplier Credit`).

## 2. Data Sources & Anti-Leakage Preparation

- **Walmart M5 Forecasting Dataset (`FOODS` Catalog)**:
  - Audited `30,490` total bottom-level item-store daily series (`1,941` days, `d_1..d_1941`), `calendar.csv`, and `6,841,121` weekly store-item prices in `sell_prices.csv`.
  - **Product-Level SKU Waste & Financial Loss Table (`eda/m5/m5_sku_insights.csv`)**: Audits all **`1,437` unique `FOODS` products** (`14,370` store-SKU series, `$1.38M` modeled overstock waste exposure) by average retail price tier (`<$2`, `$2–$4`, `>$4`), unit waste vs. dollar loss (`FOODS_3_120` `#1` dollar loss at `$14,681`; `FOODS_3_090` `#1` unit waste at `4,786` units; Top `20%` of SKUs driving `45.4%` of financial waste), and store-by-store product drill-downs.
  - **Full-Catalog BI Cube (`eda/m5/m5_bi_insights_cube.csv`)**: Aggregates all **`14,370` active `FOODS` store-item series** (`9.61M` verified units sold, `$25.14M` gross retail revenue across `10` stores) over the trailing `365` days to power click-to-cross-filter executive analytics and Power BI reporting.
  - **Anti-Leakage ML Modeling Panel (`80,673` rows × `28` columns)**: Constructed a balanced `240`-series stratified panel across all `10` stores (`CA_1..4`, `TX_1..3`, `WI_1..3`) and all `3` food departments (`FOODS_1..3`), dropped pre-launch rows without active prices, computed strictly shifted (`shift(7)`, `shift(28)`) past-only lag and rolling features (`0` missing values, zero future leakage), and reserved the final **28 days (`2016-04-25` to `2016-05-22`, `6,720` rows)** strictly as an unseen chronological holdout test set (`Train`: `73,953` rows).
- **Fresh & Rotten Fruits Vision Dataset (`bdd69gyhv8-1`, Original Unaugmented Photographs)**:
  - Scanned all **`3,200` original files** (`200` per class across `16` classes), automatically detected and removed **`1` corrupted image file**, and verified **`3,199` clean RGB photographs**.
  - Split stratified **before** any data augmentation into **`2,239` Train (70%) / `480` Validation (15%) / `480` Unseen Test (15%, `30` images/class)** so augmented views never leak across train/test splits.

## 3. Exploratory Data Analysis & Structural Retail Insights

### 3.1 Walmart M5 Catalog Share, Intermittency & Regional `SNAP` Lift
- **Category & Unit-Value Dynamics**: `FOODS` drives **`68.62%`** of total Walmart M5 unit volume. Within the trailing-year `FOODS` cube, `FOODS_3` drives `68.3%` of unit volume at `$2.34/unit` realized price, whereas `FOODS_2` commands a **`+50%` higher realized unit price (`$3.50/unit`)**, generating **`26.5%` of total dollar revenue (`$6.67M`)** from `19.8%` of unit volume.
- **Zero-Sale Intermittency (`51.62%`)**: Over half of all SKU-days (`2.71M / 5.25M`) record zero unit sales (`TX: 56.6%`, `WI: 50.1%`, `CA: 49.0%`), explaining why non-linear tree ensembles outperform smooth linear baselines.
- **Mid-Week Overstock Concentration & Calendar Shocks**: **`49.3%`** of estimated overstock buffer exposure occurs during quiet mid-week weekdays (`Wednesday` peaks), while weekends lift daily sales by **`+29.4%`**, `SNAP` benefit windows lift demand by **`+14.9%`** overall (**`+27.8%` in `WI`**, **`+14.6%` in `TX`**, **`+6.2%` in `CA`** across the full catalog), and holiday dates dip **`-2.5%`** following pre-holiday stock-ups.

![M5 EDA Overview](images/01_m5_eda_overview.png)

### 3.2 16-Class Fruit Taxonomy & Surface Contrast Audit
All `16` classes (`Fresh` vs. `Rotten` across Apple, Banana, Grape, Guava, Jujube, Orange, Pomegranate, and Strawberry) were audited for class balance, pixel resolution, and RGB channel shifts during spoilage.

![Fresh vs Rotten Sample Grid](images/02_fruits_16class_samples.png)

## 4. Machine Learning Benchmark — M5 Demand Forecasting (`Pipeline` + `TimeSeriesSplit`)

Each regression model is encapsulated inside its own self-contained `ColumnTransformer` (`OneHotEncoder` for `state_id`, `store_id`, `dept_id`; `StandardScaler` for numerical predictors) + `Pipeline` + `GridSearchCV(cv=TimeSeriesSplit(n_splits=3))` and evaluated on the unseen 28-day chronological holdout window:

| Rank | Model (`Pipeline` + `GridSearchCV`) | TimeSeries CV RMSE | Holdout Test RMSE | Holdout Test MAE | Holdout Test R² |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **LightGBM Regressor** *(Deployed Champion)* | `2.8920` | **`2.6377`** | `1.2949` | **`0.7005`** |
| **2** | **Random Forest Regressor** | `2.8275` | `2.6458` | **`1.2912`** | `0.6986` |
| **3** | **XGBoost Regressor** | `2.8302` | `2.6976` | `1.3079` | `0.6867` |
| **4** | **Decision Tree Regressor** | `2.9661` | `2.7145` | `1.3177` | `0.6828` |
| **5** | **Ridge Regression (Linear Baseline)** | `2.8198` | `2.7442` | `1.3184` | `0.6758` |

- **Key Demand Drivers**: Historical store-item velocity (`rolling_mean_7`: `25.0%`, `rolling_mean_28`: `19.6%`, `lag_28`: `17.9%`, `lag_7`: `17.7%`) accounts for **`80.1%`** of split importance, refined by `sell_price` (`5.5%`), `is_weekend` (`5.2%`), and `snap` (`3.1%`).

![5-Model ML Benchmark and Feature Drivers](images/03_ml_5model_benchmark.png)

## 5. Deep Learning Benchmark & Zero-Shot `OOD` Abstention Gate (`480` Unseen Test Images)

Each vision architecture is trained and evaluated across all **16 fruit classes** (`30` unseen test photographs per class):

| Rank | Architecture | Total Parameters | Unseen Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **CLIP ViT-B/32 + Logistic Regression (Vision Transformer)** *(Deployed Champion)* | `87,464,208` | **`98.54%`** | **`98.56%`** | **`98.54%`** | **`0.9854`** |
| **2** | **MobileNetV2 (CNN Transfer Learning)** | `2,278,480` | **`96.46%`** | `96.68%` | `96.46%` | **`0.9645`** |
| **3** | **Custom 3-Block CNN (From Scratch)** | `103,440` | **`89.79%`** | `90.03%` | `89.79%` | **`0.8952`** |
| **4** | **Baseline ANN / MLP (`Flatten` Only)** | `7,113,104` | `6.46%` | `6.64%` | `6.46%` | `0.0114` |

- **Architecture Progression & Skin-Contrast Findings**: Flattening raw RGB pixels into a dense `ANN` (`7.11M` params) destroys 2D spatial locality (`6.46%`). A **Custom 3-Block CNN (`103K` params)** reaches **`89.79%`**, **MobileNetV2** climbs to **`96.46%`**, and **CLIP ViT-B/32 + Logistic Regression** achieves **`98.54%`** (`100%` F1 on high-contrast skins such as Banana, Grape, and Guava vs. `96.67%` F1 on dark-red Strawberry and Pomegranate skins where early bruising closely resembles ripe pigment).
- **Zero-Retraining `OOD` Rejection Gate**: In deployment (`app/streamlit_app.py`), `CLIP ViT-B/32` image embeddings are checked via cosine similarity against both the `16` trained produce centroids and **38 pre-encoded negative concept anchors** (untrained fruits, vegetables, meals, people, vehicles, documents/charts), abstaining cleanly and pausing P&L calculations whenever an out-of-scope image is uploaded.

![DL 4-Model Benchmark and 16-Class Confusion Matrix](images/04_dl_16class_benchmark.png)

## 6. Repository Architecture & Modular Deliverables

```text
FoodWiseAI/
├── .streamlit/config.toml                      # Warm editorial light theme configuration
├── app/streamlit_app.py                        # Layer 4: 3-tab Streamlit BI, forecasting & vision P&L app
├── FoodWiseAI_Full_Project.ipynb               # Unified executed end-to-end master notebook
├── eda/
│   ├── m5/                                     # Layer 1A: M5_EDA.ipynb + BI cube & M5 summary CSVs
│   └── fruits/                                 # Layer 1B: Fruits_EDA.ipynb + fruits_class_counts.csv
├── ml/
│   ├── notebooks/M5_ML.ipynb                   # Layer 2: Executed 5-model M5 regression notebook
│   ├── outputs/                                # ml_model_comparison.csv + feature_importance.csv
│   └── model/best_ml_model.json                # Portable LightGBM champion demand pipeline artifact
├── dl/
│   ├── notebooks/Fruits_DL.ipynb               # Layer 3: Executed 4-model 16-class vision notebook
│   ├── outputs/                                # dl_model_comparison.csv, per_class_metrics.csv, class_names.json
│   └── model/best_cnn_fruits.json              # Portable CLIP ViT-B/32 hybrid probe & zero-shot artifact
├── powerbi/FoodWiseAI_PowerBI/                 # Microsoft Power BI Project (PBIP) & offline semantic model
├── images/                                     # Executed benchmark & EDA showcase figures
└── requirements.txt                            # Reproducible local & Streamlit Cloud dependencies
```

## 7. Limitations & Future Improvements

- **Walmart M5 Anonymization & Modeled Overstock Proxy**: Because Walmart M5 anonymizes sub-departments (`FOODS_1`, `FOODS_2`, `FOODS_3`) and reports realized unit sales rather than physical shrinkage logs, `est_waste_units` in Tab 1 and the editable `FOODS_2` crate unit economics in Tab 3 operate as transparent decision-simulation proxies. Connecting live ERP receiving logs and `USDA ERS` / `USDA FoodKeeper` APIs is a direct production next step.
- **8-Fruit Supervised Scope & Single-Crate Framing**: Supervised freshness classification currently covers `8` fruit species (`16` classes). While the `38`-concept `CLIP` OOD gate prevents false financial predictions on untrained produce, future iterations will expand training to leafy vegetables and integrate `YOLO` multi-fruit crate localization for conveyor-belt dock cameras.

## 8. Run Locally or Deploy on Streamlit Community Cloud

```bash
git clone https://github.com/VhmedSherif/FoodWiseAI.git
cd FoodWiseAI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

- **Live Deployment**: Hosted on Streamlit Community Cloud at [https://foodwise-ai-vhmed.streamlit.app/](https://foodwise-ai-vhmed.streamlit.app/) (`main` branch, entrypoint `app/streamlit_app.py`).
