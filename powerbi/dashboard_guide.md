# Power BI dashboard guide — exactly four pages

## Semantic model setup

Import the small CSVs from `outputs/eda`, `outputs/ml`, and `outputs/dl`. Rename each table to its filename without `.csv` (for example, `m5_state_summary`). Use the column types in `outputs/README.md`. The summary tables can remain disconnected; each measure names its source table explicitly, preventing double counting across state/store/category summaries.

Create the measures in `powerbi/measures.dax`. Do not import raw M5 files or raw fruit images. Page 1 uses full-data summaries; Pages 2–3 use the labeled representative sample; Page 4 uses original-image holdout results.

## Page 1 — Executive Overview

**Business questions**

- Which states, stores, and categories generate the most unit sales?
- Where are the largest item-store series counts located?
- Where should inventory, staffing, and promotional attention be prioritized?

**KPIs:** Total Sales, Series Count, number of states/stores/categories, leading state, leading category.

**Layout**

| Area | Visual | Source |
|---|---|---|
| Top row | Four KPI cards | `m5_state_summary` |
| Left middle | State total-sales bar chart | `m5_state_summary` |
| Right middle | Store total-sales bar chart | `m5_store_summary` |
| Bottom left | Category total-sales column chart | `m5_category_summary` |
| Bottom right | Store/category detail table with conditional data bars | Both summary tables |

**Filters:** state, store, and category slicers where the selected visual's table supports them. Add a text note: **“Full M5 sales history; unit sales, not revenue.”**

## Page 2 — Time, Pricing & Events

**Business questions**

- How do sales move across days, weeks, months, and weekdays?
- How are selling price, events, and SNAP associated with sales?
- Which periods merit further causal or operational investigation?

**KPIs:** sample total sales, average selling price, average SNAP share, highest-sales month, highest-average-sales event.

**Layout**

| Area | Visual | Source |
|---|---|---|
| Top row | KPI cards | `m5_time_summary` |
| Wide middle | Daily total-sales line with 28-day trend | `m5_time_summary` |
| Bottom left | Weekday average-sales column chart | `m5_weekday_summary` |
| Bottom center | Month average-sales line/column chart | `m5_month_summary` |
| Bottom right | Event and SNAP tables/bar charts | `m5_event_summary`, `m5_snap_summary` |
| Side panel | Category/month price table and price-sales scatter | `m5_price_summary`, `m5_time_summary` |

**Filters:** date, month, weekday, event, state, and SNAP indicator where available.

**Required note:** Time/price/event/SNAP analysis uses the representative sample. Associations do not prove that price, events, or SNAP caused the sales change.

## Page 3 — ML Forecast & Model Comparison

**Business questions**

- Which model has the lowest time-series CV RMSE?
- How do RMSE, MAE, and R² compare on the untouched chronological holdout?
- How closely do selected-model predictions track actual weekly units?
- Which products drive the largest errors, and which XGBoost features matter most?

**KPIs:** selected model name, CV RMSE, test RMSE, test MAE, test R², actual/predicted holdout units.

**Layout**

| Area | Visual | Source |
|---|---|---|
| Top row | Selected-model KPI cards | `ml_model_comparison` |
| Left middle | Model comparison table and RMSE/MAE clustered bars | `ml_model_comparison` |
| Right middle | Actual-vs-predicted scatter with a 45° reference | `ml_test_predictions` filtered to `selected_for_app = 1` |
| Bottom left | Highest-error product table/bar chart | `ml_highest_error_products` |
| Bottom right | Top 20 XGBoost feature-importance bars | `ml_feature_importance` |

**Filters:** model, item, store, category, and week. Keep the model-selection rule visible: **lowest CV RMSE; test data is not used to choose the app pipeline**.

**Metric notes:** RMSE penalizes large misses; MAE is average absolute error in units; R² is holdout variance explained relative to a mean baseline and can be negative.

## Page 4 — Fruit Quality DL Summary

**Business questions**

- Does CNN outperform ANN on the original-image holdout?
- How do Adam and SGD CNN variants compare?
- Which fruit/quality classes are most often confused?
- What is the collapsed Fresh/Rotten performance and rotten recall?
- Under editable assumptions, what waste-cost exposure could be avoided?

**KPIs:** ANN accuracy/F1, selected-CNN accuracy/F1, selected-CNN rotten recall, misclassification count, scenario avoided missed rotten items, scenario waste-cost reduction.

**Layout**

| Area | Visual | Source |
|---|---|---|
| Top row | ANN/CNN/optimizer KPI cards | `dl_model_comparison` |
| Left middle | Model comparison bars for accuracy and weighted F1 | `dl_model_comparison` |
| Right middle | Per-class recall or confusion table | `dl_class_metrics` |
| Bottom left | Most frequent actual→predicted class confusions | `dl_misclassifications` |
| Bottom center | Collapsed Fresh/Rotten metrics | `dl_quality_metrics`, `dl_quality_confusion` |
| Bottom right | Editable scenario assumptions and waste-cost what-if cards | `scenario_assumptions` |

**Filters:** model, fruit, quality, actual class, and predicted class where available.

**Required note:** The model recognizes 16 visual classes only and is not a food-safety test. Scenario values in `scenario_assumptions` are illustrative unless replaced with real operating data. Waste reduction is not a measured saving until validated in a controlled pilot.
