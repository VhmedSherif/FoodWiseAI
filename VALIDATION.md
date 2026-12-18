# Validation record — 2026-12-18

## Static checks

`python scripts/validate_project.py` passed:

- All required project files exist.
- `app.py` and the validation script compile.
- All four notebooks compile: 12 M5 EDA code cells, 7 fruit EDA code cells, 15 ML code cells, and 15 DL code cells.
- Every notebook code cell has an immediately preceding markdown explanation.
- The Power BI guide contains exactly four page headings.
- No raw files are present in `data/`.

## Synthetic integration checks (not real dataset results)

Temporary fixtures outside the deliverable were used to execute the notebook logic without downloading the raw Drive data:

- All M5 EDA cells ran against small synthetic wide sales/calendar/price CSVs.
- All fruit EDA cells ran against a synthetic 16-class original-image ZIP.
- All ML cells ran, including chronological splitting, causal features, fold-local preprocessing, five model fits, XGBoost importance, exports, and joblib reload/predict. Grid sizes were reduced only for the smoke run.
- All DL cells ran for one epoch per model on synthetic images, including disjoint original-entry splits, training-only augmentation, ANN/CNN/optimizer training, metrics, plots, exports, and Keras save/load/predict.
- Streamlit `AppTest` rendered EDA, ML Forecast, Fruit Quality DL, and Power BI Insights with zero exceptions.
- The ML what-if form submitted successfully and returned a finite prediction.
- A synthetic image upload submitted successfully and returned a 16-class prediction, Fresh/Rotten quality, and confidence through the saved CNN.

These checks establish code/integration validity only. They do **not** establish real M5 or fruit-model performance. Temporary synthetic outputs are not included in the project.

## Real-data execution still required

Run the four notebooks in Google Colab against the approved Drive folder to produce real EDA findings, metrics, charts, CSVs, and model weights. Then copy the small outputs and locally required artifacts into the documented folders and rerun Streamlit. Power BI Desktop is required to turn the supplied four-page specification and DAX into a `.pbix` report.
