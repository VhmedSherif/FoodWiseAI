# Layer 2 — Store-Item Demand Forecasting (`ml/`)

5-model chronological regression benchmark on the **Walmart M5 (`FOODS`)** dataset using `ColumnTransformer` + `Pipeline` + `GridSearchCV(cv=TimeSeriesSplit(n_splits=3))`.

## Structure
- `ml/notebooks/M5_ML.ipynb` — Executed training and 28-day chronological holdout evaluation notebook (`Ridge`, `Decision Tree`, `Random Forest`, `XGBoost`, and champion `LightGBM` achieving `RMSE = 2.6377`, `R2 = 0.7005`).
- `ml/outputs/` — Holdout leaderboard (`ml_model_comparison.csv`) and champion split importances (`feature_importance.csv`).
- `ml/model/best_ml_model.json` — Portable serialized champion `LightGBM` preprocessing and tree ensemble artifact loaded by `app/streamlit_app.py`.
