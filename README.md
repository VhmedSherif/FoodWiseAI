# FoodWiseAI — Retail Demand Forecasting & 16-Class Produce Freshness Intelligence

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Demand%20ML-LightGBM%20Champion%20%7C%200.701%20R%C2%B2-0F3B2E)
![MobileNetV2](https://img.shields.io/badge/Vision%20DL-CLIP%20ViT--B%2F32%20%7C%2098.54%25%20Accuracy-788C5D)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-5--Model%20TimeSeriesSplit%20GridSearchCV-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Decision%20App-C96442?logo=streamlit&logoColor=white)

## 1. Project Overview & Business Objective

Grocery retailers lose billions annually to two coupled operational failures in perishable food management: **over-ordering ahead of quiet mid-week windows** (driving spoilage waste) and **manual shelf inspection bottlenecks** (allowing deteriorating produce to cross-contaminate adjacent stock).

**FoodWiseAI** unifies store-level demand replenishment and automated produce quality screening inside a calm, single-workspace **Streamlit** decision platform:

1. **Store-Item Demand Forecasting (`M5 Walmart Forecasting — Accuracy`)**: Benchmarks **5 dedicated `Pipeline` + `GridSearchCV` (`TimeSeriesSplit`) regressors** using strictly past-only demand lags (`lag_7`, `lag_28`), rolling velocities (`rolling_mean_7`, `rolling_mean_28`), item sell prices, weekend indicators, and state `SNAP` benefit schedules.
2. **Automated Produce Freshness Inspection (`16-Class Fresh & Rotten Fruits`)**: Benchmarks **4 neural & transformer architectures** (`Baseline ANN`, `Custom 3-Block CNN`, `MobileNetV2 Transfer Learning`, and `CLIP ViT-B/32 + Logistic Regression`) across `3,200` unmodified original photographs covering **8 fruits × Fresh vs. Rotten (`16` classes)** to route borderline stock to same-day markdowns and isolate spoiled units immediately.

## 2. Data Sources & Anti-Leakage Preparation

- **Walmart M5 Forecasting Dataset (`FOODS` Catalog)**:
  - Audited `30,490` item-store daily series (`1,941` days, `d_1..d_1941`), `calendar.csv`, and `6,841,121` weekly store-item prices in `sell_prices.csv`.
  - Built a balanced stratified panel across all `10` stores (`CA_1..4`, `TX_1..3`, `WI_1..3`) and all `3` food departments (`FOODS_1..3`) over the trailing `365` days, dropping pre-launch rows without active prices and computing strictly shifted (`shift(7)`, `shift(28)`) lag and rolling features (`0` missing values, zero future leakage).
  - Reserved the final **28 days** strictly as an unseen chronological holdout test set.
- **Fresh & Rotten Fruits Vision Dataset (`bdd69gyhv8-1`, Original Unaugmented Images)**:
  - Audited all **`3,200` original photographs** (`200` images per class across `16` classes; `0` corrupted files), splitting stratified **before** any augmentation into **`2,240` Train (70%) / `480` Validation (15%) / `480` Unseen Test (15%, `30` images/class)**.

## 3. Exploratory Data Analysis (Decoupled Presentation Insights)

### 3.1 Walmart M5 Catalog Share, `SNAP` Disbursement & Weekend Demand Lift
`FOODS` drives `68.6%` of unit volume across Walmart's M5 catalog, while `SNAP` benefit windows and weekend shopping trips generate clear unit surges across California, Texas, and Wisconsin stores.

![M5 EDA Overview](images/01_m5_eda_overview.png)

### 3.2 16-Class Fruit Taxonomy (`Fresh` vs. `Rotten` Visual Inspection)
All 16 classes (`Fresh` vs. `Rotten` across Apple, Banana, Grape, Guava, Jujube, Orange, Pomegranate, and Strawberry) are balanced at `200` original photographs per class (`3,200` total).

![Fresh vs Rotten Sample Grid](images/02_fruits_16class_samples.png)

## 4. Machine Learning Benchmark — M5 Demand Forecasting (`Pipeline` + `TimeSeriesSplit`)

Each regression model is encapsulated inside its own self-contained `ColumnTransformer` (`OneHotEncoder` for `state_id`, `store_id`, `dept_id`; `StandardScaler` for numerical predictors) + `Pipeline` + `GridSearchCV(cv=TimeSeriesSplit(n_splits=3))` and evaluated on the unseen 28-day chronological test window:

| Rank | Model (`Pipeline` + `GridSearchCV`) | TimeSeries CV RMSE | Holdout Test RMSE | Holdout Test MAE | Holdout Test R² |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **LightGBM Regressor** *(Deployed Champion)* | `2.8920` | **`2.6377`** | `1.2949` | **`0.7005`** |
| **2** | **Random Forest Regressor** | `2.8275` | `2.6458` | **`1.2912`** | `0.6986` |
| **3** | **XGBoost Regressor** | `2.8302` | `2.6976` | `1.3079` | `0.6867` |
| **4** | **Decision Tree Regressor** | `2.9661` | `2.7145` | `1.3177` | `0.6828` |
| **5** | **Ridge Regression (Linear Baseline)** | `2.8198` | `2.7442` | `1.3184` | `0.6758` |

- **Key Demand Drivers**: Recent store-item velocity (`rolling_mean_7`: `25.0%`, `rolling_mean_28`: `19.6%`, `lag_28`: `17.9%`, `lag_7`: `17.7%`) accounts for `80.1%` of split importance, refined by `sell_price` (`5.5%`), `is_weekend` (`5.2%`), and `snap` (`3.1%`).

![5-Model ML Benchmark and Feature Drivers](images/03_ml_5model_benchmark.png)

## 5. Deep Learning Benchmark — 16-Class Fruit Freshness Inspection (`480` Unseen Test Images)

Each vision architecture is trained and evaluated in its own isolated cell across all **16 fruit classes** (`30` unseen test photographs per class):

| Rank | Architecture | Total Parameters | Unseen Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **CLIP ViT-B/32 + Logistic Regression (Vision Transformer)** *(Deployed Champion)* | `87,464,208` | **`98.54%`** | **`98.56%`** | **`98.54%`** | **`0.9854`** |
| **2** | **MobileNetV2 (CNN Transfer Learning)** | `2,278,480` | **`96.46%`** | `96.68%` | `96.46%` | **`0.9645`** |
| **3** | **Custom 3-Block CNN (From Scratch)** | `103,440` | **`89.79%`** | `90.03%` | `89.79%` | **`0.8952`** |
| **4** | **Baseline ANN / MLP (`Flatten` Only)** | `7,113,104` | `6.46%` | `6.64%` | `6.46%` | `0.0114` |

- **Progression Across Architectures**: Flattening raw RGB pixels into a dense `ANN` (`7.11M` params) destroys 2D spatial structure (`6.46%`). Building a **Custom 3-Block CNN (`103K` params)** from scratch reaches **`89.79%`**, **MobileNetV2 CNN Transfer Learning** climbs to **`96.46%`**, and **Vision Transformer Transfer Learning (`CLIP ViT-B/32 + Logistic Regression`)** reaches **`98.54%` unseen test accuracy** while generalizing cleanly to real-world hand-held and variable-background photographs via 4-view aspect-preserving TTA.

![DL 4-Model Benchmark and 16-Class Confusion Matrix](images/04_dl_16class_benchmark.png)

## 6. Repository Architecture & Modular Deliverables

```text
FoodWiseAI/
├── .streamlit/config.toml                      # Editorial warm light theme configuration
├── app/streamlit_app.py                        # Layer 4: Unified Streamlit replenishment & vision app
├── FoodWiseAI_Full_Project.ipynb               # Unified executed end-to-end project notebook (57 cells)
├── eda/
│   ├── m5/                                     # Layer 1A: M5_EDA.ipynb + summary CSV tables
│   └── fruits/                                 # Layer 1B: Fruits_EDA.ipynb + fruits_class_counts.csv
├── ml/
│   ├── notebooks/M5_ML.ipynb                   # Layer 2: Decoupled 5-model M5 regression notebook
│   ├── outputs/                                # ml_model_comparison.csv + feature_importance.csv
│   └── model/best_ml_model.json                # Portable LightGBM champion demand pipeline artifact
├── dl/
│   ├── notebooks/Fruits_DL.ipynb               # Layer 3: Decoupled 4-model 16-class vision notebook
│   ├── outputs/                                # dl_model_comparison.csv, per_class_metrics.csv, class_names.json
│   └── model/best_cnn_fruits.json              # Portable 16-class MobileNetV2 classifier weights
├── images/                                     # Executed benchmark & EDA showcase charts
└── requirements.txt                            # Reproducible local & Streamlit Cloud dependencies
```

## 7. Run Locally or Deploy on Streamlit Community Cloud

```bash
git clone https://github.com/VhmedSherif/FoodWiseAI.git
cd FoodWiseAI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

- **Streamlit Community Cloud**: Deploy `VhmedSherif/FoodWiseAI` (`main` branch) with main file path `app/streamlit_app.py`.
