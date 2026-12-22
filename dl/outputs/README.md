# DL Evaluation Outputs (`dl/outputs/`)

Evaluation artifacts consumed by `app/streamlit_app.py` and Power BI:
- `dl_model_comparison.csv` — 4-architecture holdout metrics (`model`, `params`, `accuracy`, `precision`, `recall`, `f1`).
- `per_class_metrics.csv` — Precision, recall, F1-score, and test support (`30` images/class) across all `16` classes.
- `class_names.json` — Ordered `0..15` class index mapping.
