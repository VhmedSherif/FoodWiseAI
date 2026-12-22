# ML Evaluation Outputs (`ml/outputs/`)

Evaluation artifacts consumed by `app/streamlit_app.py` and Power BI:
- `ml_model_comparison.csv` — 5-model holdout benchmark (`model`, `CV_RMSE`, `RMSE`, `MAE`, `R2`).
- `feature_importance.csv` — Relative feature importances from the champion `LightGBM` regressor.
