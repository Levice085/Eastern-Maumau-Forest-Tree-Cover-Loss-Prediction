"""Explore the project's sampled locations using its saved tree-loss pipeline."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

# Paths work both from the repository root and on Streamlit Community Cloud.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predictor import Predictor

FEATURES = [
    "NDVI_2024", "NDVI_2025", "NDMI_2024", "NDMI_2025",
    "NIR_change", "SWIR2_change",
]
LOSS_COLOR = [209, 74, 47, 220]
NO_LOSS_COLOR = [65, 117, 104, 120]


@st.cache_resource
def load_predictor():
    """Load the fitted pipeline once; the dashboard never trains a model."""
    return Predictor(ROOT / "models" / "mau_tree_loss_pipeline.joblib")


@st.cache_data
def load_locations():
    """Validate locations, restore the original spatial split, and predict."""
    data = pd.read_csv(ROOT / "datasets" / "mau_2025.csv")
    required = FEATURES + ["longitude", "latitude", "grid_x", "grid_y", "loss_2025"]
    missing = sorted(set(required) - set(data.columns))
    if data.empty or missing:
        raise ValueError(f"The map needs observations and all required columns. Missing: {missing}")
    if not all(pd.api.types.is_numeric_dtype(data[column]) for column in required):
        raise ValueError("Map coordinates, labels, grid coordinates, and predictors must be numeric.")
    if not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("The map data contains missing or non-finite values.")
    if not data.longitude.between(-180, 180).all() or not data.latitude.between(-90, 90).all():
        raise ValueError("Longitude or latitude is outside its valid range.")
    if not data.loss_2025.isin([0, 1]).all():
        raise ValueError("Reference labels must be 0 or 1.")
    if data.duplicated(["grid_x", "grid_y"]).any():
        raise ValueError("Repeated ground cells would overcount mapped observations.")

    # Match the notebook exactly, including CSV row order and block size.
    data["block_id"] = (
        (data.grid_x // 100).astype(int).astype(str)
        + "_" + (data.grid_y // 100).astype(int).astype(str)
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_ids, test_ids = next(splitter.split(data, groups=data.block_id))
    if set(data.iloc[train_ids].block_id) & set(data.iloc[test_ids].block_id):
        raise ValueError("A geographic block appears in both training and test data.")
    data["data_split"] = "Training"
    data.loc[test_ids, "data_split"] = "Test"
    data["location_id"] = np.arange(1, len(data) + 1)

    predictor = load_predictor()
    records = data[FEATURES].to_dict(orient="records")
    data["predicted_loss_2025"] = predictor.predict(records)["predictions"]
    data["loss_2025"] = data.loss_2025.astype(int)
    labels = {0: "No loss", 1: "Loss"}
    data["prediction"] = data.predicted_loss_2025.map(labels)
    data["reference"] = data.loss_2025.map(labels)
    return data


def test_results(data):
    """Describe only the fixed test split, independently of map filters."""
    test = data[data.data_split == "Test"]
    y, predicted = test.loss_2025, test.predicted_loss_2025
    metrics = {
        "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0),
        "F1": f1_score(y, predicted, zero_division=0),
        "Accuracy": accuracy_score(y, predicted),
    }
    return test, metrics, confusion_matrix(y, predicted, labels=[0, 1])


def main():
    st.set_page_config(page_title="Mau Forest | Tree-cover loss", page_icon="🌿", layout="wide")
    st.markdown("""
        <style>
        .stApp {background: #f7f8f4;}
        h1, h2, h3 {color: #163d32;}
        [data-testid="stMetric"] {background: white; padding: 16px; border-radius: 12px;}
        [data-testid="stSidebar"] {background: #eaf0e9;}
        </style>
    """, unsafe_allow_html=True)
    st.caption("KENYA · EASTERN MAU STUDY AREA · 2025")
    st.title("Tree-cover loss, location by location")
    st.write("Explore model predictions and reference labels at the project's sampled ground cells.")
    st.info("Sampled locations only. Gaps have not been classified. Marker size is for visibility and does not represent the area of tree loss.")

    try:
        data = load_locations()
    except Exception as error:
        st.error(f"The map could not load: {error}")
        st.stop()

    with st.sidebar:
        st.header("Explore the samples")
        layer = st.radio("Map layer", ["Model predictions", "Reference labels"])
        subset = st.selectbox("Locations", ["All sampled locations", "Test locations only", "Training locations only"])
        only_loss = st.checkbox("Show loss locations only", value=False)
        st.caption("Reference labels come from the dataset's loss_2025 column. They are not independent field observations.")
        st.divider()
        st.caption("Model: decision stump · six input predictors")
        st.caption("Training predictions describe fitted data. Independent performance is reported only for the fixed test split.")
        st.link_button("Project source", "https://github.com/Levice085/Eastern-Maumau-Forest-Tree-Cover-Loss-Prediction")

    selected_column = "predicted_loss_2025" if layer == "Model predictions" else "loss_2025"
    visible = data.copy()
    if subset == "Test locations only":
        visible = visible[visible.data_split == "Test"]
    elif subset == "Training locations only":
        visible = visible[visible.data_split == "Training"]
    if only_loss:
        visible = visible[visible[selected_column] == 1]

    first, second, third = st.columns(3)
    first.metric("Locations displayed", f"{len(visible):,}")
    second.metric("Predicted loss · displayed samples", f"{int(visible.predicted_loss_2025.sum()):,}")
    third.metric("Reference loss · displayed samples", f"{int(visible.loss_2025.sum()):,}")

    map_tab, performance_tab, about_tab = st.tabs(["Explore the map", "Test-set performance", "About this map"])
    with map_tab:
        st.subheader(layer)
        st.caption("Orange: loss · Teal: no loss. Hover over a point for details; click to inspect its predictors.")
        if visible.empty:
            st.warning("No sampled locations match these filters.")
        else:
            plot_data = visible.copy()
            plot_data["color"] = plot_data[selected_column].map(lambda value: LOSS_COLOR if value == 1 else NO_LOSS_COLOR)
            layer_object = pdk.Layer(
                "ScatterplotLayer", id="sampled_locations", data=plot_data,
                get_position="[longitude, latitude]", get_fill_color="color",
                get_radius=14, radius_min_pixels=3, radius_max_pixels=8,
                pickable=True, auto_highlight=True,
            )
            chart = pdk.Deck(
                layers=[layer_object], map_style="light", map_provider="carto",
                initial_view_state=pdk.ViewState(
                    latitude=float(data.latitude.mean()), longitude=float(data.longitude.mean()),
                    zoom=10.8, pitch=0,
                ),
                tooltip={"text": "Location {location_id} · {data_split}\nPrediction: {prediction}\nReference: {reference}\nLatitude: {latitude}\nLongitude: {longitude}"},
            )
            event = st.pydeck_chart(
                chart, height=580, on_select="rerun", selection_mode="single-object",
                key=f"map-{layer}-{subset}-{only_loss}",
            )
            picked = event.selection.get("objects", {}).get("sampled_locations", [])
            if picked:
                location = data[data.location_id == picked[0]["location_id"]].iloc[0]
                st.write(f"**Location {int(location.location_id)} · {location.data_split} sample**")
                st.dataframe(location[FEATURES].rename("Value").to_frame(), width="stretch")

        export_columns = ["location_id", "longitude", "latitude", "data_split", "block_id", "loss_2025", "predicted_loss_2025"] + FEATURES
        st.download_button(
            "Download displayed locations", visible[export_columns].to_csv(index=False),
            file_name="mau_2025_displayed_locations.csv", mime="text/csv",
        )
        with st.expander("View displayed records"):
            st.dataframe(visible[export_columns], hide_index=True, width="stretch")

    with performance_tab:
        test, metrics, matrix = test_results(data)
        st.subheader("Performance on the fixed geographic test split")
        st.caption(f"{len(test):,} test locations; {int(test.loss_2025.sum()):,} reference loss cells. These figures do not change with map filters.")
        columns = st.columns(3)
        for column, name in zip(columns, ["Precision", "Recall", "F1"]):
            column.metric(name, f"{metrics[name]:.1%}")
        st.dataframe(pd.DataFrame(matrix, index=["Reference no loss", "Reference loss"], columns=["Predicted no loss", "Predicted loss"]), width="stretch")
        st.write(f"The model detected **{matrix[1, 1]} of {matrix[1].sum()}** reference loss cells, missed **{matrix[1, 0]}**, and raised **{matrix[0, 1]}** false alerts.")
        st.caption("These results describe agreement with the reference dataset. They are not a guarantee for unsampled locations or other years.")
        st.dataframe(pd.Series(metrics, name="Score").to_frame(), width="stretch")

    with about_tab:
        st.subheader("What this dashboard shows")
        st.write("This is a retrospective 2025 tree-cover-loss study using six Sentinel-2-derived predictors. The saved model generates predictions; the loss_2025 column supplies the reference labels. A no-loss label does not mean a location has no trees.")
        st.write("Only the supplied sample locations are mapped. The dashboard does not estimate total forest loss in hectares, classify the spaces between points, identify the cause of loss, or replace field verification.")
        st.write("The training/test assignment follows the notebook: 100 × 100 grid-cell blocks, GroupShuffleSplit with test_size=0.20 and random_state=42, and the original CSV row order. Twenty percent of blocks does not imply twenty percent of observations.")
        st.write("The dashboard loads the existing fitted pipeline once and caches the sample predictions. It does not retrain or change the selected model.")


if __name__ == "__main__":
    main()
