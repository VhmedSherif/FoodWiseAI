# Champion Demand Forecasting Artifact (`ml/model/`)

- `best_ml_model.json` — Portable JSON serialization of the fitted `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) and champion `LightGBM` regressor (`n_estimators=120`, `learning_rate=0.05`, `num_leaves=31`), enabling fast, dependency-safe inference in `app/streamlit_app.py`.
