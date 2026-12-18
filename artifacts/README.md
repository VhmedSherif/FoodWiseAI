# Model artifacts

The Colab notebooks create these files for the Streamlit app:

| File | Purpose |
|---|---|
| `ml_best_pipeline.joblib` | Complete preprocessing + regression pipeline selected by time-series cross-validation |
| `ml_metadata.json` | Feature order, feature types, options, defaults, and train/test dates |
| `fruit_ann.keras` | Trained ANN for comparison |
| `fruit_cnn.keras` | Best CNN variant selected using validation F1 |
| `fruit_class_names.json` | Ordered list of the 16 image classes |
| `fruit_metadata.json` | Image size, selected CNN, and preprocessing information |

Heavy weights (`.joblib`, `.keras`, `.h5`, etc.) are excluded by `.gitignore`. Download them from Colab into this folder for local Streamlit use; do not commit them. Small JSON metadata files may be committed.

The app shows a clear setup message when an artifact is absent; it does not substitute synthetic predictions for real model outputs.
