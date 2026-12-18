# Course alignment checklist

This project follows the detailed NTI requirements supplied in the conversation. The referenced `Alexandria_AI_for_Business_14Nov` thread could not be opened from this environment (HTTP 400), so no additional rubric content is assumed. Upload the skill/thread content if a separate rubric must be checked word-for-word.

## EDA

- `01_EDA_M5.ipynb`: full shape/schema and missing-value checks; IQR outlier counts; sales and price distributions; exact full-data state/store/category totals; representative-sample seasonality, weekday, event, price, and SNAP analysis.
- `02_EDA_Fruits.ipynb`: all 16 class counts and imbalance ratio; sampled image dimensions; eight Fresh-versus-Rotten comparison rows; original ZIP only.

## Machine learning

- `03_ML_M5.ipynb`: two series per store-category, weekly aggregation, and a chronological 12-week holdout.
- The split column is assigned **before** lag features or learned preprocessing. Lag/rolling features are causal (`shift(1)`), so they never use current or future target values.
- Imputation, scaling, and one-hot encoding occur inside `Pipeline` + `ColumnTransformer`, fitted only on training rows.
- Models: Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
- Small `GridSearchCV` grids use `TimeSeriesSplit`; the app model is selected by the lowest CV RMSE, not by test score.
- Test RMSE, MAE, and R², actual/predicted exports, highest-error products, and XGBoost feature importance are included.

## Deep learning

- `04_DL_Fruits.ipynb`: original file entries are stratified into 70%/15%/15% train/validation/test **before image loading or augmentation**.
- Disjoint-entry assertions prevent train/validation/test overlap.
- Augmentation layers are inside the models and active only during training; validation/test images are never augmented.
- ANN and CNN use Batch Normalization; CNN uses Max Pooling. Adam and SGD CNN variants provide a small optimizer comparison while ANN-versus-CNN Adam remains the fair architecture comparison.
- Accuracy, weighted precision/recall/F1, macro F1, rotten recall, confusion matrices, per-class metrics, curves, and correct/incorrect examples are exported.
- The best CNN variant is selected by validation F1 for the Streamlit image uploader.

## Power BI and Streamlit

- Small CSVs are separated into `outputs/eda`, `outputs/ml`, and `outputs/dl`.
- `powerbi/dashboard_guide.md` contains exactly four pages with business questions, KPIs, visuals, filters, and layout.
- `powerbi/measures.dax` contains the corresponding measures, including an explicitly illustrative waste-reduction scenario.
- `app.py` provides EDA charts, ML comparison and what-if prediction, CNN image upload, and the four Power BI page summaries.
- Raw images, raw/huge CSVs, ZIPs, secrets, and heavy model weights are excluded by `.gitignore`.

## Scope and honesty rules

- Daily/time/event/SNAP analysis and ML use a clearly labeled representative sample; full-data totals are used where practical.
- Weekly predictions are one-step-ahead estimates using causal history, not a recursive long-horizon forecast.
- Event, price, and SNAP relationships are observational associations, not proven causal effects.
- Fruit predictions cover the dataset's 16 visual classes only; they are not a food-safety or edibility test.
- Waste-reduction values are scenario estimates until replaced with real operating assumptions and validated in a controlled pilot.
- Local smoke tests use synthetic fixtures only and are never presented as real dataset metrics.
