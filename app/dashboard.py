"""Streamlit + Folium dashboard for Andean Glacier Monitor."""

import json
import os
from pathlib import Path
from typing import Any

import folium
import joblib
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
MAPPING_PATH = MODELS_DIR / "cluster_mapping.json"

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DEFAULT_FEATURE_COLS = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]
DEFAULT_PIXEL_AREA_KM2 = 0.0004  # Sentinel-2 20m x 20m pixel
MAX_MAP_POINTS = 1500
API_CHUNK_SIZE = 20000

DATASET_OPTIONS = {
    "Sample Dataset (data/sample/glacier_features.parquet)": ROOT_DIR
    / "data"
    / "sample"
    / "glacier_features.parquet",
    "Incoming Batch (data/incoming/new_batch.parquet)": ROOT_DIR
    / "data"
    / "incoming"
    / "new_batch.parquet",
}

DEFAULT_CLUSTER_LABELS: dict[int, str] = {
    0: "Bare Rock/Soil",
    1: "Stable Snow/Ice",
    2: "Glacial Retreat",
    3: "Expanding Lagoon",
}

COLOR_PALETTE = ["#8c6d46", "#2b8cbe", "#e34a33", "#08519c", "#31a354", "#756bb1"]


@st.cache_data(show_spinner=False)
def load_cluster_mapping() -> tuple[dict[int, str], list[str], float]:
    """Load cluster labels, feature names, and pixel area from models/cluster_mapping.json."""
    if not MAPPING_PATH.exists():
        return dict(DEFAULT_CLUSTER_LABELS), list(DEFAULT_FEATURE_COLS), DEFAULT_PIXEL_AREA_KM2

    with MAPPING_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    raw_labels = data.get("cluster_to_label", {})
    labels = (
        {int(k): str(v) for k, v in raw_labels.items()}
        if raw_labels
        else dict(DEFAULT_CLUSTER_LABELS)
    )
    features = list(data.get("features", DEFAULT_FEATURE_COLS))
    pixel_area_km2 = float(data.get("pixel_area_km2", DEFAULT_PIXEL_AREA_KM2))
    return labels, features, pixel_area_km2


def _color_for_cluster(cluster_id: int, label: str) -> str:
    """Assign a consistent color based on semantic label or cluster index."""
    lowered = label.lower()
    if "rock" in lowered or "roca" in lowered:
        return "#8c6d46"
    if "snow" in lowered or "nieve" in lowered or "stable" in lowered:
        return "#2b8cbe"
    if "retreat" in lowered or "retroceso" in lowered:
        return "#e34a33"
    if "lagoon" in lowered or "laguna" in lowered:
        return "#08519c"
    return COLOR_PALETTE[cluster_id % len(COLOR_PALETTE)]


@st.cache_data(show_spinner=False)
def load_dataset(path_str: str) -> pd.DataFrame:
    """Load a Parquet dataset from disk."""
    return pd.read_parquet(path_str)


@st.cache_resource(show_spinner=False)
def load_local_models() -> tuple[Any, Any]:
    """Load scaler and KMeans model directly for offline fallback."""
    if not SCALER_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Local model artifacts not found in {MODELS_DIR}. "
            "Run scripts/create_mock_artifacts.py or place trained artifacts in models/."
        )
    scaler = joblib.load(SCALER_PATH)
    kmeans = joblib.load(MODEL_PATH)
    return scaler, kmeans


def predict_with_api_or_fallback(
    df: pd.DataFrame,
    feature_cols: list[str],
    cluster_labels: dict[int, str],
) -> tuple[pd.DataFrame, str, str | None]:
    """Predict clusters via FastAPI (chunked for large batches), falling back to local models."""
    result_df = df.copy()
    observations = df[feature_cols].to_dict(orient="records")

    try:
        all_clusters: list[int] = []
        all_labels: list[str] = []
        for start in range(0, len(observations), API_CHUNK_SIZE):
            chunk = observations[start : start + API_CHUNK_SIZE]
            response = requests.post(
                f"{API_URL}/predict",
                json={"observations": chunk},
                timeout=10,
            )
            response.raise_for_status()
            predictions = response.json()["predictions"]
            all_clusters.extend(int(item["cluster"]) for item in predictions)
            all_labels.extend(str(item["label"]) for item in predictions)

        result_df["cluster"] = all_clusters
        result_df["cluster_label"] = all_labels
        return result_df, "FastAPI Backend", None
    except Exception as exc:
        scaler, kmeans = load_local_models()
        scaled = scaler.transform(df[feature_cols].to_numpy())
        if hasattr(kmeans, "cluster_centers_"):
            scaled = scaled.astype(kmeans.cluster_centers_.dtype, copy=False)
        clusters = kmeans.predict(scaled)
        result_df["cluster"] = [int(c) for c in clusters]
        result_df["cluster_label"] = [
            cluster_labels.get(int(c), f"Cluster {int(c)}") for c in clusters
        ]
        fallback_reason = (
            f"FastAPI backend at `{API_URL}` is unreachable ({type(exc).__name__}). "
            "Running in local fallback mode using `models/scaler.pkl` and `models/kmeans_model.pkl`."
        )
        return result_df, "Local Fallback", fallback_reason


def build_cluster_map(
    df: pd.DataFrame,
    cluster_labels: dict[int, str],
) -> tuple[folium.Map, int, int]:
    """Create a lightweight Folium map, sampling large DataFrames for smooth rendering."""
    total_rows = len(df)
    if total_rows > MAX_MAP_POINTS:
        map_df = df.sample(n=MAX_MAP_POINTS, random_state=42)
    else:
        map_df = df

    center_lat = float(map_df["lat"].mean())
    center_lon = float(map_df["lon"].mean())

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="OpenStreetMap",
    )

    for row in map_df.to_dict(orient="records"):
        cid = int(row["cluster"])
        label = str(row["cluster_label"])
        color = _color_for_cluster(cid, label)
        tooltip_html = (
            f"<b>Cluster:</b> {cid} - {label}<br>"
            f"<b>Lat / Lon:</b> {row['lat']:.5f}, {row['lon']:.5f}<br>"
            f"<b>NDSI:</b> {row['ndsi']:.3f} | <b>NDWI:</b> {row['ndwi']:.3f}<br>"
            f"<b>Delta NDSI:</b> {row['delta_ndsi']:.3f}"
        )
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            weight=1,
            tooltip=folium.Tooltip(tooltip_html),
        ).add_to(fmap)

    legend_items = "".join(
        f'<div style="margin: 3px 0;">'
        f'<span style="display:inline-block;width:12px;height:12px;'
        f'background:{_color_for_cluster(cid, label)};border-radius:50%;margin-right:6px;"></span>'
        f"{cid}: {label}</div>"
        for cid, label in sorted(cluster_labels.items())
    )
    legend_html = (
        '<div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999; '
        "background: rgba(255, 255, 255, 0.92); padding: 10px 12px; border-radius: 6px; "
        'border: 1px solid #ccc; font-size: 12px; color: #222;">'
        "<b>Cluster Legend</b>"
        f"{legend_items}"
        "</div>"
    )
    fmap.get_root().html.add_child(folium.Element(legend_html))
    return fmap, len(map_df), total_rows


def get_latest_mlflow_metrics() -> dict[str, Any] | None:
    """Read latest MLflow run metrics from ./mlflow.db or ./mlruns if available."""
    mlflow_db = ROOT_DIR / "mlflow.db"
    mlruns_dir = ROOT_DIR / "mlruns"
    if not mlflow_db.exists() and not mlruns_dir.exists():
        return None

    try:
        import mlflow

        tracking_uri = f"sqlite:///{mlflow_db.as_posix()}" if mlflow_db.exists() else mlruns_dir.as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        runs = mlflow.search_runs(
            search_all_experiments=True,
            order_by=["start_time DESC"],
            max_results=1,
        )
        if not isinstance(runs, pd.DataFrame) or runs.empty:
            return None
        row = runs.iloc[0]
        metrics = {
            col.replace("metrics.", ""): round(float(row[col]), 4)
            for col in runs.columns
            if col.startswith("metrics.") and pd.notna(row[col])
        }
        return {
            "run_id": row.get("run_id", "N/A"),
            "status": row.get("status", "N/A"),
            "metrics": metrics,
        }
    except Exception:
        return None


def main() -> None:
    st.set_page_config(
        page_title="Andean Glacier Monitor",
        page_icon="🏔️",
        layout="wide",
    )

    cluster_labels, feature_cols, pixel_area_km2 = load_cluster_mapping()

    # Sidebar controls
    st.sidebar.header("Monitoring Controls")
    selected_label = st.sidebar.selectbox(
        "Dataset Batch",
        options=list(DATASET_OPTIONS.keys()),
    )
    if selected_label is None:
        return
    dataset_path = DATASET_OPTIONS[selected_label]

    if not dataset_path.exists():
        st.error(
            f"Dataset not found: `{dataset_path}`. "
            "Run `python scripts/create_mock_artifacts.py` or place real datasets in data/."
        )
        return

    raw_df = load_dataset(str(dataset_path))
    predicted_df, inference_mode, fallback_notice = predict_with_api_or_fallback(
        raw_df, feature_cols, cluster_labels
    )

    date_col = "date" if "date" in predicted_df.columns else "fecha"
    available_dates = sorted(predicted_df[date_col].astype(str).unique().tolist())
    selected_dates = st.sidebar.multiselect(
        "Filter by Date",
        options=available_dates,
        default=available_dates,
    )

    available_clusters = sorted(predicted_df["cluster_label"].unique().tolist())
    selected_clusters = st.sidebar.multiselect(
        "Filter by Cluster Type",
        options=available_clusters,
        default=available_clusters,
    )

    alert_threshold_pct = st.sidebar.slider(
        "Retreat/Lagoon Alert Threshold %",
        min_value=0.0,
        max_value=100.0,
        value=25.0,
        step=1.0,
    )
    st.sidebar.caption(f"Inference source: **{inference_mode}**")

    # Main header
    st.title("Andean Glacier Monitor")
    st.markdown(
        "Unsupervised Sentinel-2 NDSI/NDWI clustering for tracking glacial retreat and "
        "high-risk proglacial lagoons across the **Cordillera Vilcanota / Apolobamba**."
    )

    if fallback_notice:
        st.info(fallback_notice)

    filtered_df = predicted_df[
        predicted_df[date_col].astype(str).isin(selected_dates)
        & predicted_df["cluster_label"].isin(selected_clusters)
    ].copy()

    if filtered_df.empty:
        st.warning("No pixels match the current sidebar filters.")
        return

    # KPIs (supports both English and Spanish cluster labels from cluster_mapping.json)
    total_pixels = len(filtered_df)
    lowered_labels = filtered_df["cluster_label"].str.lower()
    retreat_pixels = int(
        (lowered_labels.str.contains("retreat") | lowered_labels.str.contains("retroceso")).sum()
    )
    lagoon_pixels = int(
        (lowered_labels.str.contains("lagoon") | lowered_labels.str.contains("laguna")).sum()
    )

    retreat_area_km2 = retreat_pixels * pixel_area_km2
    lagoon_area_km2 = lagoon_pixels * pixel_area_km2
    retreat_pct = (retreat_pixels / total_pixels) * 100.0
    lagoon_pct = (lagoon_pixels / total_pixels) * 100.0

    is_high_risk = retreat_pct > alert_threshold_pct or lagoon_pct > alert_threshold_pct
    status_label = "High Risk" if is_high_risk else "Normal"

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Pixels Analyzed", f"{total_pixels:,}")
    kpi2.metric("Estimated Retreat Area (km²)", f"{retreat_area_km2:.4f}", f"{retreat_pct:.1f}%")
    kpi3.metric("Lagoon Risk Area (km²)", f"{lagoon_area_km2:.4f}", f"{lagoon_pct:.1f}%")
    kpi4.metric(
        "Active Status / Alert",
        status_label,
        f"Threshold: {alert_threshold_pct:.0f}%",
        delta_color="inverse" if is_high_risk else "normal",
    )

    # Map & distribution chart
    map_col, chart_col = st.columns([3, 2])

    with map_col:
        st.subheader("Spatial Cluster Distribution")
        cluster_map, plotted_rows, total_filtered = build_cluster_map(filtered_df, cluster_labels)
        if plotted_rows < total_filtered:
            st.caption(
                f"Displaying a random sample of {plotted_rows:,} out of {total_filtered:,} "
                "filtered pixels for smooth interactive rendering."
            )
        st_folium(cluster_map, use_container_width=True, height=460, returned_objects=[])

    with chart_col:
        st.subheader("Category Distribution")
        dist_df = (
            filtered_df.groupby("cluster_label", as_index=False)
            .size()
            .rename(columns={"size": "Pixels"})
        )
        dist_df["Area (km²)"] = (dist_df["Pixels"] * pixel_area_km2).round(4)
        metric_choice = st.radio(
            "Chart Metric",
            options=["Pixels", "Area (km²)"],
            horizontal=True,
        )
        st.bar_chart(dist_df.set_index("cluster_label")[metric_choice])

    # Expandable filtered data table
    with st.expander("View Filtered Pixel Data"):
        st.dataframe(filtered_df.head(5000), width="stretch")
        if len(filtered_df) > 5000:
            st.caption(f"Previewing first 5,000 of {len(filtered_df):,} filtered rows.")

    # Bottom Export / Summary section
    st.divider()
    st.subheader("Export / Summary")
    summary_col, mlflow_col = st.columns([1, 1])

    with summary_col:
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Predictions (CSV)",
            data=csv_bytes,
            file_name="andean_glacier_predictions.csv",
            mime="text/csv",
        )
        st.caption(
            f"Showing {total_pixels:,} pixels across {len(selected_dates)} date(s) "
            f"({total_pixels * pixel_area_km2:.4f} km² total coverage at 20m resolution, "
            f"{pixel_area_km2} km²/pixel)."
        )

    with mlflow_col:
        mlflow_info = get_latest_mlflow_metrics()
        if mlflow_info and mlflow_info["metrics"]:
            st.markdown(
                f"**Latest MLflow Run:** `{mlflow_info['run_id']}` "
                f"(Status: `{mlflow_info['status']}`)"
            )
            st.json(mlflow_info["metrics"])
        else:
            st.info(
                "MLflow quality metrics are not logged yet. "
                "Once training runs are tracked in `mlruns/` or `mlflow.db`, quality metrics "
                "will appear here automatically."
            )


if __name__ == "__main__":
    main()
