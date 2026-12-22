# Layer 3 — 16-Class Produce Freshness Computer Vision (`dl/`)

4-architecture deep learning benchmark across `16` Fresh & Rotten fruit classes evaluated on `480` unseen holdout test images (`30` per class).

## Structure
- `dl/notebooks/Fruits_DL.ipynb` — Executed comparison of `Baseline ANN (MLP)` (`6.46%`), `Custom 3-Block CNN` (`89.79%`), `MobileNetV2 Transfer Learning` (`96.46%`), and champion `CLIP ViT-B/32 + Logistic Regression` (`98.54%`).
- `dl/outputs/` — Benchmark metrics (`dl_model_comparison.csv`), per-class precision/recall/F1 (`per_class_metrics.csv`), and ordered label mapping (`class_names.json`).
- `dl/model/best_cnn_fruits.json` — Portable `CLIP ViT-B/32` linear-probe + zero-shot hybrid specification consumed by `app/streamlit_app.py` alongside the 38-concept Out-of-Distribution (`OOD`) abstention gate.
