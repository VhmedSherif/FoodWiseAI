from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="FoodWiseAI", page_icon="🍎", layout="wide")


@st.cache_data
def load_csv(relative_path):
    """Load a small project export, or return None when it has not been generated."""
    path = ROOT / relative_path
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def load_ml_pipeline():
    return joblib.load(ROOT / "artifacts" / "ml_best_pipeline.joblib")


@st.cache_resource
def load_fruit_model():
    # TensorFlow is imported only when image prediction is requested.
    import tensorflow as tf

    model = tf.keras.models.load_model(
        ROOT / "artifacts" / "fruit_cnn.keras", compile=False
    )
    metadata = json.loads((ROOT / "artifacts" / "fruit_metadata.json").read_text())
    class_names = json.loads((ROOT / "artifacts" / "fruit_class_names.json").read_text())
    return model, metadata, class_names


def setup_message(notebook_name, folder):
    st.info(
        f"Run `{notebook_name}` in Google Colab, then copy its small exports "
        f"into `{folder}`. Raw data and heavy weights should not be pushed to GitHub."
    )


def show_project_image(relative_path, caption):
    path = ROOT / relative_path
    if path.exists():
        st.image(str(path), caption=caption, width=800)


def eda_page():
    st.header("Exploratory Data Analysis")
    walmart_tab, fruit_tab = st.tabs(["M5 Walmart", "Fresh & Rotten Fruits"])

    with walmart_tab:
        state = load_csv("outputs/eda/m5_state_summary.csv")
        if state is None:
            setup_message("01_EDA_M5.ipynb", "outputs/eda")
        else:
            st.subheader("Full-data sales overview")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total unit sales", f"{state['total_sales'].sum():,.0f}")
            col2.metric("Item-store series", f"{state['series_count'].sum():,.0f}")
            col3.metric("States", state["state_id"].nunique())
            st.bar_chart(state.set_index("state_id")["total_sales"])

            store = load_csv("outputs/eda/m5_store_summary.csv")
            category = load_csv("outputs/eda/m5_category_summary.csv")
            if store is not None and category is not None:
                left, right = st.columns(2)
                with left:
                    st.subheader("Stores")
                    st.bar_chart(store.set_index("store_id")["total_sales"])
                with right:
                    st.subheader("Categories")
                    st.bar_chart(category.set_index("cat_id")["total_sales"])

            time = load_csv("outputs/eda/m5_time_summary.csv")
            if time is not None:
                st.subheader("Daily sales trend — representative sample")
                time["date"] = pd.to_datetime(time["date"])
                time["sales_28d_avg"] = time["total_sales"].rolling(28, min_periods=1).mean()
                st.line_chart(time.set_index("date")[["total_sales", "sales_28d_avg"]])
                st.caption("Time, price, event, and SNAP summaries use the labeled representative sample.")

            with st.expander("Weekday, event, SNAP, and price tables"):
                for label, path in [
                    ("Weekday", "outputs/eda/m5_weekday_summary.csv"),
                    ("Events", "outputs/eda/m5_event_summary.csv"),
                    ("SNAP", "outputs/eda/m5_snap_summary.csv"),
                    ("Price by category and month", "outputs/eda/m5_price_summary.csv"),
                    ("Missing values and outliers", "outputs/eda/m5_quality_summary.csv"),
                ]:
                    frame = load_csv(path)
                    if frame is not None:
                        st.markdown(f"**{label}**")
                        st.dataframe(frame)

        show_project_image("outputs/eda/m5_distributions.png", "M5 sales and price distributions")
        show_project_image("outputs/eda/m5_group_comparison.png", "Full-data state, store, and category totals")

    with fruit_tab:
        distribution = load_csv("outputs/eda/fruit_class_distribution.csv")
        if distribution is None:
            setup_message("02_EDA_Fruits.ipynb", "outputs/eda")
        else:
            st.subheader("Original-image class distribution")
            st.bar_chart(distribution.set_index("class_name")["image_count"])
            largest = distribution["image_count"].max()
            smallest = distribution["image_count"].min()
            st.metric("Largest/smallest class ratio", f"{largest / smallest:.2f}×")
            dimensions = load_csv("outputs/eda/fruit_dimension_summary.csv")
            if dimensions is not None:
                st.dataframe(dimensions)
        show_project_image("outputs/eda/fruit_sample_grid.png", "One original Fresh and Rotten example per fruit")


def ml_page():
    st.header("ML Forecast & Model Comparison")
    comparison = load_csv("outputs/ml/ml_model_comparison.csv")
    if comparison is None:
        setup_message("03_ML_M5.ipynb", "outputs/ml")
        return

    st.dataframe(comparison)
    selected = comparison[comparison["selected_for_app"] == 1]
    if not selected.empty:
        best = selected.iloc[0]
        st.success(
            f"App pipeline: **{best['model']}** — selected by lowest time-series CV RMSE "
            f"({best['cv_rmse']:.3f}). Test scores remain a final holdout evaluation."
        )
    st.bar_chart(comparison.set_index("model")[["rmse", "mae"]])
    st.caption("RMSE penalizes large misses; MAE is the average error in units; R² compares against a mean baseline.")

    importance = load_csv("outputs/ml/ml_feature_importance.csv")
    if importance is not None:
        st.subheader("XGBoost feature importance")
        top = importance.head(20).sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["importance"])
        ax.set_xlabel("Importance")
        fig.tight_layout()
        st.pyplot(fig)

    predictions = load_csv("outputs/ml/ml_test_predictions.csv")
    if predictions is not None:
        st.subheader("Actual vs. predicted weekly sales")
        model_name = st.selectbox("Prediction model", sorted(predictions["model"].unique()))
        plot_data = predictions[predictions["model"] == model_name]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(plot_data["actual"], plot_data["predicted"], alpha=0.35, s=18)
        low = min(plot_data["actual"].min(), plot_data["predicted"].min())
        high = max(plot_data["actual"].max(), plot_data["predicted"].max())
        ax.plot([low, high], [low, high], "r--", label="Perfect prediction")
        ax.set(xlabel="Actual units", ylabel="Predicted units", title=model_name)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    errors = load_csv("outputs/ml/ml_highest_error_products.csv")
    if errors is not None:
        with st.expander("Highest-error products"):
            st.dataframe(errors)

    st.subheader("Interactive what-if prediction")
    metadata_path = ROOT / "artifacts" / "ml_metadata.json"
    rows = load_csv("outputs/ml/ml_prediction_rows.csv")
    model_path = ROOT / "artifacts" / "ml_best_pipeline.joblib"
    if not metadata_path.exists() or rows is None or not model_path.exists():
        st.info("Download `ml_best_pipeline.joblib` and `ml_metadata.json` from Colab into `artifacts/` to enable prediction.")
        return

    metadata = json.loads(metadata_path.read_text())
    pipeline = load_ml_pipeline()
    row_labels = rows["id"].astype(str) + " | " + rows["week_start"].astype(str)
    selected_index = st.selectbox("Start from a holdout row", range(len(rows)), format_func=lambda i: row_labels.iloc[i])
    row = rows.iloc[selected_index]
    features = metadata["feature_columns"]
    numeric = set(metadata["numeric_features"])
    values = {}

    with st.form("ml_prediction_form"):
        left, right = st.columns(2)
        for index, feature in enumerate(features):
            target = left if index % 2 == 0 else right
            with target:
                if feature in numeric:
                    current = pd.to_numeric(row[feature], errors="coerce")
                    if pd.isna(current):
                        current = metadata["numeric_defaults"][feature]
                    step = 1.0 if feature in {"year", "month", "week_of_year", "wm_yr_wk", "snap", "sales_lag_1", "sales_lag_4"} else 0.01
                    values[feature] = st.number_input(feature, value=float(current), step=step)
                else:
                    options = [str(value) for value in metadata["categorical_options"].get(feature, [])]
                    current = str(row[feature])
                    if current not in options:
                        options.append(current)
                    values[feature] = st.selectbox(feature, options, index=options.index(current))
        submitted = st.form_submit_button("Predict weekly unit sales")

    if submitted:
        input_row = pd.DataFrame([[values[feature] for feature in features]], columns=features)
        prediction = float(np.ravel(pipeline.predict(input_row))[0])
        st.metric("Predicted weekly unit sales", f"{prediction:,.2f}")
        st.caption(
            f"Original holdout actual before your edits: {float(row['sales']):,.0f} units. "
            "This is a one-step-ahead estimate using causal lag history, not a long-horizon forecast."
        )


def dl_page():
    st.header("Fruit Quality Deep Learning")
    comparison = load_csv("outputs/dl/dl_model_comparison.csv")
    if comparison is None:
        setup_message("04_DL_Fruits.ipynb", "outputs/dl")
    else:
        st.dataframe(comparison)
        selected = comparison[comparison["selected_for_app"] == 1]
        if not selected.empty:
            best = selected.iloc[0]
            st.success(f"Image uploader uses **{best['model']}**, selected by validation F1.")
        st.bar_chart(comparison.set_index("model")[["test_accuracy", "test_f1_weighted"]])

        class_metrics = load_csv("outputs/dl/dl_class_metrics.csv")
        if class_metrics is not None:
            with st.expander("Per-class precision, recall, F1, and support"):
                model_name = st.selectbox("Class-metric model", sorted(class_metrics["model"].unique()), key="class_model")
                st.dataframe(class_metrics[class_metrics["model"] == model_name])
        misclassified = load_csv("outputs/dl/dl_misclassifications.csv")
        if misclassified is not None:
            with st.expander("Most frequent class confusions"):
                st.dataframe(misclassified)
        quality = load_csv("outputs/dl/dl_quality_metrics.csv")
        if quality is not None:
            with st.expander("Collapsed Fresh vs. Rotten metrics"):
                st.dataframe(quality)

    show_project_image("outputs/dl/dl_training_curves.png", "Loss and accuracy curves")
    show_project_image("outputs/dl/dl_confusion_matrices.png", "ANN and selected-CNN confusion matrices")
    show_project_image("outputs/dl/dl_sample_predictions.png", "Correct and incorrect CNN test predictions")

    scenario = load_csv("outputs/dl/scenario_assumptions.csv")
    if scenario is not None:
        with st.expander("Illustrative waste-reduction assumptions"):
            st.dataframe(scenario)
            st.warning("Scenario values are not measured savings. Replace them with real operating data and validate with a controlled pilot.")

    st.subheader("CNN image prediction")
    model_path = ROOT / "artifacts" / "fruit_cnn.keras"
    metadata_path = ROOT / "artifacts" / "fruit_metadata.json"
    classes_path = ROOT / "artifacts" / "fruit_class_names.json"
    if not all(path.exists() for path in [model_path, metadata_path, classes_path]):
        st.info("Download `fruit_cnn.keras`, `fruit_metadata.json`, and `fruit_class_names.json` from Colab into `artifacts/` to enable image prediction.")
        return

    uploaded = st.file_uploader("Upload a fruit image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    st.image(image, caption="Uploaded image", width=280)
    if not st.button("Predict fruit class"):
        return

    model, metadata, class_names = load_fruit_model()
    size = tuple(metadata["image_size"])
    array = np.asarray(image.resize(size), dtype=np.float32)
    array = np.expand_dims(array, axis=0)  # Rescaling is inside the saved model.
    with st.spinner("Running the CNN..."):
        probabilities = model.predict(array, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]
    best_index = int(order[0])
    predicted_class = class_names[best_index]
    quality, fruit = predicted_class.split(" ", maxsplit=1)

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted class", predicted_class)
    col2.metric("Quality", quality)
    col3.metric("Confidence", f"{probabilities[best_index]:.1%}")
    st.write(f"Fruit type: **{fruit}**")
    top = pd.DataFrame({
        "class": [class_names[index] for index in order[:5]],
        "confidence": probabilities[order[:5]],
    }).set_index("class")
    st.bar_chart(top)
    st.caption("The model recognizes 16 visual dataset classes only; this is not a food-safety or edibility assessment.")


def powerbi_page():
    st.header("Four-Page Power BI Insight Summary")
    st.markdown("Build instructions and layouts: `powerbi/dashboard_guide.md`. Measures: `powerbi/measures.dax`.")

    pages = [
        ("Page 1 — Executive Overview", [
            "Which states, stores, and categories generate the most unit sales?",
            "Where should inventory and staffing attention be prioritized?",
        ], "outputs/eda/m5_state_summary.csv"),
        ("Page 2 — Time, Pricing & Events", [
            "How do sales move by day, week, and month?",
            "How are price, events, and SNAP associated with sales?",
        ], "outputs/eda/m5_time_summary.csv"),
        ("Page 3 — ML Forecast & Model Comparison", [
            "Which model has the lowest CV error and how does it perform on the holdout?",
            "Which products contribute the largest forecast errors?",
        ], "outputs/ml/ml_model_comparison.csv"),
        ("Page 4 — Fruit Quality DL Summary", [
            "Does CNN outperform ANN, and which optimizer performs best?",
            "Which fruit classes are confused, and what waste-cost scenario follows from rotten recall?",
        ], "outputs/dl/dl_model_comparison.csv"),
    ]
    for title, questions, source in pages:
        with st.expander(title, expanded=True):
            for question in questions:
                st.markdown(f"- {question}")
            frame = load_csv(source)
            if frame is None:
                st.caption(f"Run the relevant notebook to populate `{source}`.")
            else:
                st.dataframe(frame.head(10))
    st.warning("Price/event/SNAP results are associations. Waste reduction is an illustrative scenario until validated with real operating data.")


st.sidebar.title("FoodWiseAI")
page = st.sidebar.radio("Navigate", ["EDA", "ML Forecast", "Fruit Quality DL", "Power BI Insights"])
st.sidebar.caption("Raw data stays in Google Drive. This app reads only small exports and locally downloaded artifacts.")

if page == "EDA":
    eda_page()
elif page == "ML Forecast":
    ml_page()
elif page == "Fruit Quality DL":
    dl_page()
else:
    powerbi_page()
