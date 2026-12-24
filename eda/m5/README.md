# Layer 1A — Walmart M5 Exploratory Data Analysis (`eda/m5/`)

Executed exploratory analysis and aggregated retail BI tables for the **Walmart M5 Forecasting — Accuracy (`FOODS`)** catalog.

## Contents
- `M5_EDA.ipynb` — Executed EDA notebook auditing raw M5 tables, anti-leakage lag preparation (`80,673` clean modeling rows), category share (`68.62%` `FOODS`), seasonality, store distribution, `SNAP` demand lift, and `IQR` price distributions.
- `m5_sku_insights.csv` — Trailing-year product-level SKU loss & velocity table (`14,370` store-SKU series across all `1,437` unique `FOODS` products and `10` stores: `avg_price`, `units_sold`, `revenue`, `est_waste_units`, `est_waste_dollars`, `zero_days`) powering the **Products & SKUs** BI page in Tab 1.
- `m5_bi_insights_cube.csv` — Trailing-year aggregated BI cube (`5,697` slices across `14,370` `FOODS` SKUs, `10` stores, `FOODS_1..3`, calendar regimes, `zero_sku_days`, and modeled overstock exposure) powering Tab 1 of `app/streamlit_app.py` and Power BI.
- `M5_data_dictionary.csv` — Schema and example values for the 28 clean modeling columns.
- `m5_dept_summary.csv`, `m5_state_snap_summary.csv`, `m5_store_summary.csv` — Department, state `SNAP`, and store-level benchmark summaries.
