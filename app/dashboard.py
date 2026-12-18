"""Executive Alpine-Slate Streamlit + Folium + Altair Dashboard for Andean Glacier Monitor."""

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import folium
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CORDILLERAS_DATA_DIR = DATA_DIR / "cordilleras"
REPORTS_DIR = DATA_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"
CORDILLERAS_MODELS_DIR = MODELS_DIR / "cordilleras"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
PCA_PATH = MODELS_DIR / "pca_model.pkl"
ISO_FOREST_PATH = MODELS_DIR / "isolation_forest.pkl"
MAPPING_PATH = MODELS_DIR / "cluster_mapping.json"
MLRUNS_DIR = ROOT_DIR / "mlruns"

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DEFAULT_FEATURE_COLS = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]
DEFAULT_PIXEL_AREA_KM2 = 0.0004  # Sentinel-2 20m x 20m pixel
MAX_MAP_POINTS = 1500
MAX_SCATTER_POINTS = 2000
API_CHUNK_SIZE = 20000

SAMPLE_PATH = DATA_DIR / "sample" / "glacier_features.parquet"
INCOMING_PATH = DATA_DIR / "incoming" / "new_batch.parquet"

CORDILLERA_OPTIONS: dict[str, str] = {
    "Cordillera Vilcanota — Ausangate (Cusco)": "vilcanota",
    "Cordillera Blanca — Pastoruri (Áncash)": "blanca",
    "Cordillera Huaytapallana (Junín)": "huaytapallana",
    "Cordillera Apolobamba — Ananea (Puno)": "apolobamba",
}

BATCH_OPTIONS: dict[str, str] = {
    "Base Dataset (2024)": "base",
    "Incoming Batch (2026)": "incoming",
}

DEFAULT_CLUSTER_LABELS: dict[int, str] = {
    0: "Bare Rock/Soil",
    1: "Stable Snow/Ice",
    2: "Glacial Retreat",
    3: "Expanding Lagoon",
}

COLOR_PALETTE = ["#a8a29e", "#38bdf8", "#f97316", "#2563eb", "#34d399", "#a78bfa"]

TRANSLATIONS: dict[str, dict[str, str]] = {
    "English": {
        "lang_label": "Language / Idioma",
        "sidebar_header": "Command Controls",
        "dataset_batch": "Dataset Batch",
        "filter_date": "Filter by Date",
        "filter_cluster": "Filter by Cluster Type",
        "alert_threshold": "Retreat/Lagoon Alert Threshold %",
        "telemetry": "System Telemetry",
        "inference": "Inference",
        "resolution": "Resolution",
        "models": "Models",
        "hero_title": "Andean Glacier Monitor — Executive Command Center",
        "hero_subtitle": (
            "Satellite Earth Observation & Unsupervised MLOps for tracking glacial retreat and "
            "proglacial lagoon risk across <b>Cordillera Vilcanota / Ausangate, Peru</b>."
        ),
        "no_pixels": "No pixels match the current sidebar filters.",
        "alert_high": "ALERT: High Risk threshold exceeded",
        "alert_normal": "Status Normal:",
        "retreat_word": "Glacial Retreat",
        "lagoon_word": "Expanding Lagoon",
        "below_thresh": "remain below the",
        "risk_thresh": " risk threshold",
        "status_high": "High Risk",
        "status_normal": "Normal",
        "kpi_total": "Total Pixels Analyzed",
        "kpi_stable": "Stable Snow/Ice (km²)",
        "kpi_retreat": "Estimated Retreat Area (km²)",
        "kpi_lagoon": "Lagoon Risk Area (km²)",
        "kpi_anom": "Anomalous Pixels",
        "kpi_status": "Active Status / Alert",
        "threshold": "Threshold",
        "tab_geo": "Satellite Map & Location Inspector",
        "tab_charts": "Spectral, Temporal & Risk Charts",
        "tab_models": "Unsupervised Models & Live Simulator",
        "tab_mlops": "Pipeline, MLflow & Data Export",
        "map_tip": "Click any marker on the satellite map or select a risk hotspot below to inspect a ~550m radius zone in real time.",
        "hotspot_label": "Quick Zone / Hotspot Focus",
        "hotspot_custom": "Custom Map Click / Center",
        "hotspot_retreat": "Hotspot: Peak Glacial Retreat",
        "hotspot_lagoon": "Hotspot: Peak Lagoon Expansion",
        "hotspot_anom": "Hotspot: Most Extreme Anomaly",
        "showing_sample": "Showing {plotted:,} sampled pixels out of {total:,} filtered pixels.",
        "inspector_title": "Selected Location Inspector",
        "center_radius": "Center: `({lat:.5f}, {lon:.5f})` · Radius: ~550m",
        "no_local": "No pixels inside this radius. Click directly on a colored marker.",
        "local_pixels": "Local Pixels",
        "local_anom": "Local Anomalies",
        "dominant": "Dominant",
        "cov_title": "Coverage & Area by Category",
        "chart_metric": "Chart Metric",
        "batch_comp_title": "Base vs. Incoming Batch Comparison",
        "need_both": "Both Sample and Incoming datasets are needed for batch comparison.",
        "spec_title": "Spectral & Temporal Signatures per Cluster",
        "anom_cat_title": "Anomalous Pixels by Category (Isolation Forest)",
        "disp_title": "NDSI vs. NDWI Spectral Dispersion (Sampled)",
        "sim_title": "Live Pixel Simulator (K-Means + PCA 2D + Isolation Forest)",
        "sim_caption": "Move the sliders to simulate any Sentinel-2 pixel and observe how all 3 trained models classify it in real time.",
        "pred_cat": "Predicted Category",
        "anom_detected": "ANOMALY",
        "anom_normal": "Normal",
        "pca_title": "PCA 2D Projection (`PC1` vs `PC2`)",
        "top_anom_title": "Top 15 Most Extreme Anomalies",
        "no_anom": "No anomalous pixels detected in the current filtered selection.",
        "s2_title": "Sentinel-2 L2A Ingestion Metadata",
        "mlflow_title": "MLflow Experiment Tracking & Model Selection (`k=2..8`)",
        "no_mlflow": "No MLflow runs found yet.",
        "full_summary_title": "Full AOI Training Summary (`resumen_clusters.csv` — 439,575 pixels)",
        "export_title": "Data Explorer & CSV Export",
        "view_data": "View Filtered Pixel Data (first 5,000 rows)",
        "dl_pred": "Download Filtered Predictions (CSV)",
        "dl_sum": "Download Cluster Summary (CSV)",
        "peru_region_label": "Peru Cordillera / Region Focus",
        "map_view_label": "Map Zoom / View",
        "map_view_aoi": "Active Cordillera AOI",
        "map_view_peru": "Peru National Overview (All 4 Ranges)",
        "live_coord_title": "Live Prediction for Selected Coordinate",
        "aoi_mode_badge": "Data Mode: Real Sentinel-2 AOI Pixels (Vilcanota)",
        "sim_mode_badge": "Data Mode: Live Model Inference (Outside Vilcanota AOI)",
    },
    "Español": {
        "lang_label": "Language / Idioma",
        "sidebar_header": "Controles de Monitoreo",
        "dataset_batch": "Lote de Datos",
        "filter_date": "Filtrar por Fecha",
        "filter_cluster": "Filtrar por Tipo de Cluster",
        "alert_threshold": "Umbral de Alerta Retroceso/Laguna %",
        "telemetry": "Telemetría del Sistema",
        "inference": "Inferencia",
        "resolution": "Resolución",
        "models": "Modelos",
        "hero_title": "Andean Glacier Monitor — Centro de Comando Ejecutivo",
        "hero_subtitle": (
            "Observación satelital y MLOps no supervisado para monitorear retroceso glaciar y "
            "lagunas proglaciares en riesgo en la <b>Cordillera Vilcanota / Ausangate, Perú</b>."
        ),
        "no_pixels": "Ningún píxel coincide con los filtros actuales.",
        "alert_high": "ALERTA: Umbral de Alto Riesgo superado",
        "alert_normal": "Estado Normal:",
        "retreat_word": "Retroceso Glaciar",
        "lagoon_word": "Laguna en Expansión",
        "below_thresh": "permanecen debajo del umbral de riesgo de",
        "risk_thresh": "",
        "status_high": "Alto Riesgo",
        "status_normal": "Normal",
        "kpi_total": "Píxeles Analizados",
        "kpi_stable": "Nieve/Hielo Estable (km²)",
        "kpi_retreat": "Área de Retroceso (km²)",
        "kpi_lagoon": "Área de Laguna en Riesgo (km²)",
        "kpi_anom": "Píxeles Anómalos",
        "kpi_status": "Estado / Alerta Activa",
        "threshold": "Umbral",
        "tab_geo": "Mapa Satelital e Inspector de Zona",
        "tab_charts": "Gráficas Espectrales, Temporales y Riesgo",
        "tab_models": "Modelos No Supervisados y Simulador",
        "tab_mlops": "Pipeline, MLflow y Exportación",
        "map_tip": "Haz clic en cualquier punto del mapa satelital o elige un punto crítico abajo para inspeccionar un radio de ~550 m en tiempo real.",
        "hotspot_label": "Enfoque Rápido / Punto Crítico",
        "hotspot_custom": "Clic en Mapa / Centro",
        "hotspot_retreat": "Punto Crítico: Mayor Retroceso Glaciar",
        "hotspot_lagoon": "Punto Crítico: Mayor Expansión de Laguna",
        "hotspot_anom": "Punto Crítico: Anomalía Más Extrema",
        "showing_sample": "Mostrando {plotted:,} píxeles muestreados de {total:,} píxeles filtrados.",
        "inspector_title": "Inspector de Ubicación Seleccionada",
        "center_radius": "Centro: `({lat:.5f}, {lon:.5f})` · Radio: ~550 m",
        "no_local": "No hay píxeles en este radio. Haz clic directamente sobre un marcador.",
        "local_pixels": "Píxeles Locales",
        "local_anom": "Anomalías Locales",
        "dominant": "Dominante",
        "cov_title": "Cobertura y Área por Categoría",
        "chart_metric": "Métrica del Gráfico",
        "batch_comp_title": "Comparación Lote Base vs. Lote Entrante",
        "need_both": "Se requieren ambos datasets (Base y Entrante) para comparar.",
        "spec_title": "Firmas Espectrales y Temporales por Cluster",
        "anom_cat_title": "Píxeles Anómalos por Categoría (Isolation Forest)",
        "disp_title": "Dispersión Espectral NDSI vs. NDWI (Muestra)",
        "sim_title": "Simulador de Píxeles en Vivo (K-Means + PCA 2D + Isolation Forest)",
        "sim_caption": "Mueve los deslizadores para simular cualquier píxel Sentinel-2 y ver cómo lo clasifican los 3 modelos entrenados en tiempo real.",
        "pred_cat": "Categoría Predicha",
        "anom_detected": "ANOMALÍA",
        "anom_normal": "Normal",
        "pca_title": "Proyección PCA 2D (`PC1` vs `PC2`)",
        "top_anom_title": "Top 15 Anomalías Más Extremas",
        "no_anom": "No se detectaron píxeles anómalos en la selección actual.",
        "s2_title": "Metadatos de Ingesta Sentinel-2 L2A",
        "mlflow_title": "Seguimiento MLflow y Selección de Modelo (`k=2..8`)",
        "no_mlflow": "Aún no hay ejecuciones de MLflow registradas.",
        "full_summary_title": "Resumen Completo del AOI (`resumen_clusters.csv` — 439,575 píxeles)",
        "export_title": "Explorador de Datos y Exportación CSV",
        "view_data": "Ver Datos Filtrados (primeras 5,000 filas)",
        "dl_pred": "Descargar Predicciones Filtradas (CSV)",
        "dl_sum": "Descargar Resumen por Cluster (CSV)",
        "peru_region_label": "Enfoque Cordillera / Región del Perú",
        "map_view_label": "Vista / Zoom del Mapa",
        "map_view_aoi": "Cordillera Activa (Detalle)",
        "map_view_peru": "Vista Nacional del Perú (4 Cordilleras)",
        "live_coord_title": "Predicción en Vivo para la Coordenada Seleccionada",
        "aoi_mode_badge": "Modo: Píxeles Reales Sentinel-2 AOI (Vilcanota)",
        "sim_mode_badge": "Modo: Inferencia en Vivo del Modelo (Fuera de AOI Vilcanota)",
    },
}


def apply_alpine_executive_theme() -> None:
    """Apply cohesive Deep Alpine Slate & Glacial Cyan styling per Impeccable craft floor."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace;
        }
        ::selection {
            background: rgba(56, 189, 248, 0.32);
            color: #f8fafc;
        }
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #0b1320;
        }
        ::-webkit-scrollbar-thumb {
            background: #263854;
            border-radius: 999px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #38bdf8;
        }
        .stApp {
            background: radial-gradient(circle at 85% 5%, #16243b 0%, #0b1320 52%, #080e18 100%);
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background-color: #0d1726;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', 'Inter', sans-serif !important;
            color: #f8fafc !important;
            letter-spacing: -0.02em;
        }
        p, span, label, .stCaption {
            color: #cbd5e1;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(155deg, #162235 0%, #0f1929 100%);
            border: 1px solid #263854;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.35);
            transition: border-color 180ms ease-out, box-shadow 180ms ease-out;
        }
        [data-testid="stMetric"]:hover {
            border-color: #38bdf8;
            box-shadow: 0 8px 22px rgba(14, 165, 233, 0.14);
        }
        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-size: 0.78rem !important;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        [data-testid="stMetricValue"] {
            font-family: 'Space Grotesk', 'Inter', sans-serif !important;
            color: #f8fafc !important;
            font-size: 1.5rem !important;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }
        .exec-hero {
            background: linear-gradient(125deg, #0f172a 0%, #172554 55%, #0c4a6e 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 14px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
        }
        .exec-hero h1 {
            margin: 0 0 6px 0;
            font-size: 1.8rem;
            color: #f8fafc !important;
        }
        .exec-hero p {
            margin: 0 0 14px 0;
            color: #cbd5e1;
            font-size: 0.95rem;
            max-width: 72ch;
            line-height: 1.5;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .pill {
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.32);
            color: #7dd3fc;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #0f1929;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid #1e293b;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: transparent;
            color: #94a3b8;
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            transition: background-color 150ms ease, color 150ms ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #f8fafc;
            background-color: rgba(56, 189, 248, 0.08);
        }
        .stTabs [aria-selected="true"] {
            background-color: #1d4ed8 !important;
            color: #ffffff !important;
        }
        .stDownloadButton > button {
            background-color: #1e293b;
            color: #f8fafc;
            border: 1px solid #38bdf866;
            border-radius: 8px;
            font-weight: 600;
            transition: border-color 160ms ease, background-color 160ms ease;
        }
        .stDownloadButton > button:hover {
            background-color: #1d4ed8;
            border-color: #38bdf8;
            color: #ffffff;
        }
        .stDownloadButton > button:focus-visible,
        [data-baseweb="tab"]:focus-visible {
            outline: 2px solid #38bdf8 !important;
            outline-offset: 2px !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #263854;
            border-radius: 10px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_chart(chart: alt.Chart, height: int = 300) -> alt.Chart:
    """Apply consistent transparent Alpine Slate styling to any Altair chart."""
    return (
        chart.properties(height=height)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
        .configure_axis(
            labelColor="#cbd5e1",
            titleColor="#e2e8f0",
            gridColor="#1e293b",
            domainColor="#334155",
            tickColor="#334155",
        )
        .configure_legend(
            labelColor="#cbd5e1",
            titleColor="#f8fafc",
            orient="bottom",
        )
    )


@st.cache_data(show_spinner=False)
def load_cluster_metadata(cordillera: str = "vilcanota") -> dict[str, Any]:
    """Load cluster labels, features, pixel area, and Sentinel-2 scene metadata for a cordillera."""
    c_map_path = CORDILLERAS_MODELS_DIR / cordillera / "cluster_mapping.json"
    map_path = c_map_path if c_map_path.exists() else MAPPING_PATH
    if not map_path.exists():
        return {
            "labels": dict(DEFAULT_CLUSTER_LABELS),
            "features": list(DEFAULT_FEATURE_COLS),
            "pixel_area_km2": DEFAULT_PIXEL_AREA_KM2,
            "resolution_m": 20,
            "bbox_wgs84": [-71.3, -13.88, -71.18, -13.76],
            "scenes": {},
        }

    with map_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    raw_labels = data.get("cluster_to_label", {})
    labels = (
        {int(k): str(v) for k, v in raw_labels.items()}
        if raw_labels
        else dict(DEFAULT_CLUSTER_LABELS)
    )
    return {
        "labels": labels,
        "features": list(data.get("features", DEFAULT_FEATURE_COLS)),
        "pixel_area_km2": float(data.get("pixel_area_km2", DEFAULT_PIXEL_AREA_KM2)),
        "resolution_m": int(data.get("resolucion_m", 20)),
        "bbox_wgs84": data.get("bbox_wgs84", []),
        "scenes": data.get("escenas", {}),
        "quality_metrics": data.get("quality_metrics", {}),
    }


def _color_for_cluster(cluster_id: int, label: str) -> str:
    """Assign a consistent semantic color for each land-cover cluster."""
    lowered = label.lower()
    if "húmedo" in lowered or "humedo" in lowered:
        return "#64748b"
    if "rock" in lowered or "roca" in lowered:
        return "#a8a29e"
    if "snow" in lowered or "nieve" in lowered or "stable" in lowered:
        return "#38bdf8"
    if "retreat" in lowered or "retroceso" in lowered:
        return "#f97316"
    if "lagoon" in lowered or "laguna" in lowered:
        return "#2563eb"
    return COLOR_PALETTE[cluster_id % len(COLOR_PALETTE)]


def _cluster_color_scale(cluster_labels: dict[int, str]) -> alt.Scale:
    """Build an Altair color scale matching map markers."""
    domain = [cluster_labels[cid] for cid in sorted(cluster_labels)]
    range_colors = [_color_for_cluster(cid, cluster_labels[cid]) for cid in sorted(cluster_labels)]
    return alt.Scale(domain=domain, range=range_colors)


@st.cache_data(show_spinner=False)
def load_dataset(path_str: str) -> pd.DataFrame:
    """Load a Parquet dataset from disk."""
    return pd.read_parquet(path_str)


@st.cache_resource(show_spinner=False)
def load_local_models(cordillera: str = "vilcanota") -> tuple[Any, Any, Any | None, Any | None]:
    """Load scaler, KMeans, PCA, and Isolation Forest models for a cordillera."""
    c_dir = CORDILLERAS_MODELS_DIR / cordillera
    use_dir = c_dir if (c_dir / "scaler.pkl").exists() and (c_dir / "kmeans_model.pkl").exists() else MODELS_DIR
    scaler_p = use_dir / "scaler.pkl"
    kmeans_p = use_dir / "kmeans_model.pkl"
    pca_p = use_dir / "pca_model.pkl"
    iso_p = use_dir / "isolation_forest.pkl"
    if not scaler_p.exists() or not kmeans_p.exists():
        raise FileNotFoundError(
            f"Local model artifacts not found in {use_dir}. "
            "Run python src/train.py or place trained artifacts in models/."
        )
    pca = joblib.load(pca_p) if pca_p.exists() else None
    iso_forest = joblib.load(iso_p) if iso_p.exists() else None
    return joblib.load(scaler_p), joblib.load(kmeans_p), pca, iso_forest


def predict_single_observation(
    obs: dict[str, float],
    feature_cols: list[str],
    cluster_labels: dict[int, str],
    cordillera: str = "vilcanota",
) -> dict[str, Any]:
    """Predict a single pixel observation in real time via API or local fallback."""
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            json={"cordillera": cordillera, "observations": [obs]},
            timeout=3,
        )
        resp.raise_for_status()
        item = resp.json()["predictions"][0]
        return {"source": "FastAPI Backend", **item}
    except Exception:
        scaler, kmeans, pca, iso_forest = load_local_models(cordillera)
        arr = np.array([[obs[c] for c in feature_cols]], dtype=np.float64)
        scaled = scaler.transform(arr)
        scaled_km = (
            scaled.astype(kmeans.cluster_centers_.dtype, copy=False)
            if hasattr(kmeans, "cluster_centers_")
            else scaled
        )
        cid = int(kmeans.predict(scaled_km)[0])
        pca_coords = pca.transform(scaled)[0] if pca is not None else [None, None]
        is_anom = bool(iso_forest.predict(scaled)[0] == -1) if iso_forest is not None else False
        score = (
            round(float(iso_forest.decision_function(scaled)[0]), 4)
            if iso_forest is not None
            else None
        )
        return {
            "source": "Local Fallback",
            "cluster": cid,
            "label": cluster_labels.get(cid, f"Cluster {cid}"),
            "pca_1": round(float(pca_coords[0]), 4) if pca_coords[0] is not None else None,
            "pca_2": round(float(pca_coords[1]), 4) if pca_coords[1] is not None else None,
            "is_anomaly": is_anom,
            "anomaly_score": score,
        }


@st.cache_data(show_spinner=False)
def predict_dataframe(
    path_str: str,
    feature_cols: tuple[str, ...],
    cluster_labels: dict[int, str],
    cordillera: str = "vilcanota",
) -> tuple[pd.DataFrame, str, str | None]:
    """Load a dataset and predict clusters, PCA coords, and anomalies."""
    df = load_dataset(path_str)
    result_df = df.copy()
    feat_list = list(feature_cols)
    observations = df[feat_list].to_dict(orient="records")

    try:
        all_clusters: list[int] = []
        all_labels: list[str] = []
        all_pca1: list[float | None] = []
        all_pca2: list[float | None] = []
        all_anom: list[bool] = []
        all_scores: list[float | None] = []
        for start in range(0, len(observations), API_CHUNK_SIZE):
            chunk = observations[start : start + API_CHUNK_SIZE]
            response = requests.post(
                f"{API_URL}/predict",
                json={"cordillera": cordillera, "observations": chunk},
                timeout=10,
            )
            response.raise_for_status()
            predictions = response.json()["predictions"]
            all_clusters.extend(int(item["cluster"]) for item in predictions)
            all_labels.extend(str(item["label"]) for item in predictions)
            all_pca1.extend(item.get("pca_1") for item in predictions)
            all_pca2.extend(item.get("pca_2") for item in predictions)
            all_anom.extend(bool(item.get("is_anomaly", False)) for item in predictions)
            all_scores.extend(item.get("anomaly_score") for item in predictions)

        result_df["cluster"] = all_clusters
        result_df["cluster_label"] = all_labels
        result_df["pca_1"] = all_pca1
        result_df["pca_2"] = all_pca2
        result_df["is_anomaly"] = all_anom
        result_df["anomaly_score"] = all_scores
        return result_df, "FastAPI Backend", None
    except Exception as exc:
        scaler, kmeans, pca, iso_forest = load_local_models(cordillera)
        scaled = scaler.transform(df[feat_list].to_numpy())
        scaled_km = (
            scaled.astype(kmeans.cluster_centers_.dtype, copy=False)
            if hasattr(kmeans, "cluster_centers_")
            else scaled
        )
        clusters = kmeans.predict(scaled_km)
        result_df["cluster"] = [int(c) for c in clusters]
        result_df["cluster_label"] = [
            cluster_labels.get(int(c), f"Cluster {int(c)}") for c in clusters
        ]
        if pca is not None:
            coords = pca.transform(scaled)
            result_df["pca_1"] = coords[:, 0].round(4)
            result_df["pca_2"] = coords[:, 1].round(4)
        else:
            result_df["pca_1"] = None
            result_df["pca_2"] = None

        if iso_forest is not None:
            result_df["is_anomaly"] = iso_forest.predict(scaled) == -1
            result_df["anomaly_score"] = iso_forest.decision_function(scaled).round(4)
        else:
            result_df["is_anomaly"] = False
            result_df["anomaly_score"] = None

        fallback_reason = (
            f"FastAPI backend at `{API_URL}` is unreachable ({type(exc).__name__}). "
            "Running in local fallback mode using trained models in `models/`."
        )
        return result_df, "Local Fallback", fallback_reason


def build_cluster_map(
    df: pd.DataFrame,
    cluster_labels: dict[int, str],
    highlight_point: tuple[float, float] | None = None,
    zoom_start: int = 11,
) -> tuple[folium.Map, int, int]:
    """Create a satellite Folium map across Peru with click-to-inspect support."""
    total_rows = len(df)
    map_df = df.sample(n=MAX_MAP_POINTS, random_state=42) if total_rows > MAX_MAP_POINTS else df

    center_lat = highlight_point[0] if highlight_point else float(map_df["lat"].mean())
    center_lon = highlight_point[1] if highlight_point else float(map_df["lon"].mean())

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
    )

    # Reference pins for major Peruvian glaciated cordilleras
    cordillera_pins = [
        ("Cordillera Vilcanota — Ausangate (Cusco)", -13.810, -71.240),
        ("Cordillera Blanca — Pastoruri (Áncash)", -9.926, -77.193),
        ("Cordillera Huaytapallana (Junín)", -11.918, -75.048),
        ("Cordillera Apolobamba — Ananea (Puno)", -14.667, -69.517),
    ]
    for region_name, r_lat, r_lon in cordillera_pins:
        folium.Marker(
            location=[r_lat, r_lon],
            tooltip=region_name,
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(fmap)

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
            fill_opacity=0.85,
            weight=1,
            tooltip=folium.Tooltip(tooltip_html),
        ).add_to(fmap)

    if highlight_point is not None:
        folium.Circle(
            location=[highlight_point[0], highlight_point[1]],
            radius=550,
            color="#38bdf8",
            fill=True,
            fill_opacity=0.18,
            weight=2,
            tooltip="Selected Inspection Zone (~550m radius)",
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
        "background: rgba(15, 23, 42, 0.90); padding: 10px 12px; border-radius: 8px; "
        'border: 1px solid #38bdf8; font-size: 12px; color: #f8fafc;">'
        "<b>Cluster Legend</b>"
        f"{legend_items}"
        "</div>"
    )
    hover_css = """
    <style>
    path.leaflet-interactive {
        transition: stroke 120ms ease, stroke-width 120ms ease, fill-opacity 120ms ease;
    }
    path.leaflet-interactive:hover {
        stroke: #ffffff !important;
        stroke-width: 3px !important;
        fill-opacity: 1.0 !important;
    }
    </style>
    """
    fmap.get_root().html.add_child(folium.Element(hover_css))
    fmap.get_root().html.add_child(folium.Element(legend_html))
    return fmap, len(map_df), total_rows


def inspect_location_window(
    df: pd.DataFrame,
    target_lat: float,
    target_lon: float,
    radius_deg: float = 0.005,
) -> pd.DataFrame:
    """Return all pixels within a geographic window (~550m) around a selected coordinate."""
    mask = (df["lat"].sub(target_lat).abs() <= radius_deg) & (
        df["lon"].sub(target_lon).abs() <= radius_deg
    )
    return df[mask].copy()


def get_latest_mlflow_metrics() -> dict[str, Any] | None:
    """Read latest MLflow run metrics from ./mlflow.db or ./mlruns if available."""
    mlflow_db = ROOT_DIR / "mlflow.db"
    if not mlflow_db.exists() and not MLRUNS_DIR.exists():
        return None

    try:
        import mlflow

        tracking_uri = (
            f"sqlite:///{mlflow_db.as_posix()}" if mlflow_db.exists() else MLRUNS_DIR.as_uri()
        )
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


def find_report_csv(filename: str, cordillera: str = "vilcanota") -> pd.DataFrame | None:
    """Find and load a CSV report from data/reports/<cordillera>/ or mlruns/."""
    c_csv = REPORTS_DIR / cordillera / filename
    if c_csv.exists():
        return pd.read_csv(c_csv)
    root_csv = REPORTS_DIR / filename
    if root_csv.exists():
        return pd.read_csv(root_csv)
    if MLRUNS_DIR.exists():
        matches = list(MLRUNS_DIR.rglob(filename))
        if matches:
            return pd.read_csv(matches[0])
    return None


def summarize_clusters(df: pd.DataFrame, pixel_area_km2: float) -> pd.DataFrame:
    """Compute per-cluster counts, coverage %, area km², and mean spectral indices."""
    total = len(df)
    summary = (
        df.groupby(["cluster", "cluster_label"], as_index=False)
        .agg(
            Pixels=("cluster", "size"),
            Anomalies=("is_anomaly", "sum") if "is_anomaly" in df.columns else ("cluster", lambda _: 0),
            Mean_NDSI=("ndsi", "mean"),
            Mean_NDWI=("ndwi", "mean"),
            Mean_Delta_NDSI=("delta_ndsi", "mean"),
            Mean_Delta_NDWI=("delta_ndwi", "mean"),
        )
        .sort_values("cluster")
    )
    summary["Share (%)"] = ((summary["Pixels"] / total) * 100.0).round(2)
    summary["Area (km²)"] = (summary["Pixels"] * pixel_area_km2).round(4)
    for col in ["Mean_NDSI", "Mean_NDWI", "Mean_Delta_NDSI", "Mean_Delta_NDWI"]:
        summary[col] = summary[col].round(4)
    return summary.rename(
        columns={
            "cluster": "Cluster ID",
            "cluster_label": "Category",
            "Mean_NDSI": "Mean NDSI",
            "Mean_NDWI": "Mean NDWI",
            "Mean_Delta_NDSI": "Mean ΔNDSI",
            "Mean_Delta_NDWI": "Mean ΔNDWI",
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="Andean Glacier Monitor",
        page_icon="🏔️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_alpine_executive_theme()

    # Language selector at top of sidebar
    lang = st.sidebar.radio(
        "Language / Idioma",
        options=["English", "Español"],
        horizontal=True,
    )
    t = TRANSLATIONS[lang]

    # Sidebar controls
    st.sidebar.header(t["sidebar_header"])
    cordillera_names = list(CORDILLERA_OPTIONS.keys())
    if "pending_cordillera" in st.session_state:
        st.session_state["active_cordillera"] = st.session_state.pop("pending_cordillera")
    if "active_cordillera" not in st.session_state:
        st.session_state["active_cordillera"] = cordillera_names[0]

    selected_cordillera_label = st.sidebar.selectbox(
        t["peru_region_label"],
        options=cordillera_names,
        key="active_cordillera",
    )
    if selected_cordillera_label is None:
        return
    cordillera_slug = CORDILLERA_OPTIONS[selected_cordillera_label]

    selected_batch_label = st.sidebar.selectbox(
        t["dataset_batch"],
        options=list(BATCH_OPTIONS.keys()),
    )
    if selected_batch_label is None:
        return
    batch_kind = BATCH_OPTIONS[selected_batch_label]

    meta = load_cluster_metadata(cordillera_slug)
    cluster_labels: dict[int, str] = meta["labels"]
    feature_cols: list[str] = meta["features"]
    pixel_area_km2: float = meta["pixel_area_km2"]
    color_scale = _cluster_color_scale(cluster_labels)

    c_dataset_path = CORDILLERAS_DATA_DIR / cordillera_slug / f"{batch_kind}.parquet"
    fallback_path = SAMPLE_PATH if batch_kind == "base" else INCOMING_PATH
    dataset_path = c_dataset_path if c_dataset_path.exists() else fallback_path

    if not dataset_path.exists():
        st.error(
            f"Dataset not found: `{dataset_path}`. "
            "Run `python scripts/create_mock_artifacts.py` or place real datasets in data/."
        )
        return

    predicted_df, inference_mode, fallback_notice = predict_dataframe(
        str(dataset_path), tuple(feature_cols), cluster_labels, cordillera=cordillera_slug
    )

    date_col = "date" if "date" in predicted_df.columns else "fecha"
    available_dates = sorted(predicted_df[date_col].astype(str).unique().tolist())
    selected_dates = st.sidebar.multiselect(
        t["filter_date"],
        options=available_dates,
        default=available_dates,
    )

    available_clusters = sorted(predicted_df["cluster_label"].unique().tolist())
    selected_clusters = st.sidebar.multiselect(
        t["filter_cluster"],
        options=available_clusters,
        default=available_clusters,
    )

    alert_threshold_pct = st.sidebar.slider(
        t["alert_threshold"],
        min_value=0.0,
        max_value=100.0,
        value=25.0,
        step=1.0,
    )
    st.sidebar.divider()
    st.sidebar.markdown(f"**{t['telemetry']}**")
    st.sidebar.caption(
        f"- **{t['inference']}:** {inference_mode}\n"
        f"- **{t['resolution']}:** {meta['resolution_m']}m × {meta['resolution_m']}m ({pixel_area_km2} km²/px)\n"
        f"- **{t['models']}:** K-Means (`k={len(cluster_labels)}`), PCA (2D), Isolation Forest"
    )

    qm = meta.get("quality_metrics", {})
    sil_val = qm.get("silhouette")
    db_val = qm.get("davies_bouldin")
    pca_var = qm.get("pca_variance")
    conf_tier = (
        ("High" if lang == "English" else "Alta")
        if isinstance(sil_val, (int, float)) and sil_val >= 0.60
        else ("Good" if lang == "English" else "Buena")
    )
    conf_label = "Model Confidence" if lang == "English" else "Confianza del Modelo"
    sil_pill = f"<span class='pill'>Silhouette: {sil_val:.4f} ({conf_tier})</span>" if sil_val else ""

    # Executive Hero Banner
    st.markdown(
        f"""
        <div class="exec-hero">
            <h1>{t['hero_title']}</h1>
            <p>{t['hero_subtitle']}</p>
            <div class="pill-row">
                <span class="pill">Sentinel-2 L2A · 20m</span>
                <span class="pill">K-Means (k={len(cluster_labels)})</span>
                <span class="pill">PCA 2D Projection</span>
                <span class="pill">Isolation Forest</span>
                {sil_pill}
                <span class="pill">{t['inference']}: {inference_mode}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if fallback_notice:
        st.info(fallback_notice)

    filtered_df = predicted_df[
        predicted_df[date_col].astype(str).isin(selected_dates)
        & predicted_df["cluster_label"].isin(selected_clusters)
    ].copy()

    if filtered_df.empty:
        st.warning(t["no_pixels"])
        return

    # KPIs
    total_pixels = len(filtered_df)
    total_area_km2 = total_pixels * pixel_area_km2
    lowered = filtered_df["cluster_label"].str.lower()

    stable_pixels = int((lowered.str.contains("snow") | lowered.str.contains("nieve")).sum())
    retreat_pixels = int((lowered.str.contains("retreat") | lowered.str.contains("retroceso")).sum())
    lagoon_pixels = int((lowered.str.contains("lagoon") | lowered.str.contains("laguna")).sum())
    anomaly_pixels = int(filtered_df["is_anomaly"].sum()) if "is_anomaly" in filtered_df.columns else 0

    stable_area_km2 = stable_pixels * pixel_area_km2
    retreat_area_km2 = retreat_pixels * pixel_area_km2
    lagoon_area_km2 = lagoon_pixels * pixel_area_km2

    stable_pct = (stable_pixels / total_pixels) * 100.0
    retreat_pct = (retreat_pixels / total_pixels) * 100.0
    lagoon_pct = (lagoon_pixels / total_pixels) * 100.0
    anomaly_pct = (anomaly_pixels / total_pixels) * 100.0

    is_high_risk = retreat_pct > alert_threshold_pct or lagoon_pct > alert_threshold_pct
    status_label = t["status_high"] if is_high_risk else t["status_normal"]

    if is_high_risk:
        st.error(
            f"**{t['alert_high']}** (> {alert_threshold_pct:.1f}%): "
            f"{t['retreat_word']} = {retreat_pct:.2f}%, {t['lagoon_word']} = {lagoon_pct:.2f}%."
        )
    else:
        st.success(
            f"**{t['alert_normal']}** {t['retreat_word']} ({retreat_pct:.2f}%) & {t['lagoon_word']} ({lagoon_pct:.2f}%) "
            f"{t['below_thresh']} {alert_threshold_pct:.1f}%{t['risk_thresh']}."
        )

    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
    kpi1.metric(t["kpi_total"], f"{total_pixels:,}", f"{total_area_km2:.2f} km²")
    kpi2.metric(t["kpi_stable"], f"{stable_area_km2:.2f}", f"{stable_pct:.1f}%")
    kpi3.metric(t["kpi_retreat"], f"{retreat_area_km2:.2f}", f"{retreat_pct:.1f}%")
    kpi4.metric(t["kpi_lagoon"], f"{lagoon_area_km2:.2f}", f"{lagoon_pct:.1f}%")
    kpi5.metric(t["kpi_anom"], f"{anomaly_pixels:,}", f"{anomaly_pct:.2f}%")
    kpi6.metric(
        t["kpi_status"],
        status_label,
        f"{t['threshold']}: {alert_threshold_pct:.0f}%",
        delta_color="inverse" if is_high_risk else "normal",
    )

    summary_df = summarize_clusters(filtered_df, pixel_area_km2)

    # Executive Tabs
    tab_geo, tab_charts, tab_models, tab_mlops = st.tabs(
        [
            t["tab_geo"],
            t["tab_charts"],
            t["tab_models"],
            t["tab_mlops"],
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Peru Geospatial Inspector & Live Prediction
    # ------------------------------------------------------------------
    with tab_geo:
        st.caption(t["map_tip"])

        retreat_subset = filtered_df[lowered.str.contains("retreat") | lowered.str.contains("retroceso")]
        lagoon_subset = filtered_df[lowered.str.contains("lagoon") | lowered.str.contains("laguna")]
        preset_options: dict[str, tuple[float, float] | None] = {t["hotspot_custom"]: None}
        if not retreat_subset.empty:
            top_retreat = retreat_subset.loc[retreat_subset["delta_ndsi"].idxmin()]
            preset_options[t["hotspot_retreat"]] = (
                float(top_retreat["lat"]),
                float(top_retreat["lon"]),
            )
        if not lagoon_subset.empty:
            top_lagoon = lagoon_subset.loc[lagoon_subset["delta_ndwi"].idxmax()]
            preset_options[t["hotspot_lagoon"]] = (
                float(top_lagoon["lat"]),
                float(top_lagoon["lon"]),
            )
        if "is_anomaly" in filtered_df.columns and filtered_df["is_anomaly"].any():
            top_anom = filtered_df.loc[filtered_df["anomaly_score"].idxmin()]
            preset_options[t["hotspot_anom"]] = (
                float(top_anom["lat"]),
                float(top_anom["lon"]),
            )

        ctrl_col1, ctrl_col2 = st.columns([1, 1])
        view_options = [t["map_view_peru"]] + cordillera_names
        with ctrl_col1:
            selected_view = st.selectbox(
                t["map_view_label"],
                options=view_options,
                index=view_options.index(selected_cordillera_label),
            )
        with ctrl_col2:
            selected_preset = st.selectbox(
                t["hotspot_label"],
                options=list(preset_options.keys()),
            )

        if selected_view in CORDILLERA_OPTIONS and selected_view != selected_cordillera_label:
            st.session_state["pending_cordillera"] = selected_view
            st.rerun()

        hotspot_pt = preset_options.get(selected_preset)
        if hotspot_pt is not None:
            highlight_pt: tuple[float, float] | None = hotspot_pt
            map_zoom = 12
        elif selected_view == t["map_view_peru"]:
            highlight_pt = (-12.000, -74.000)
            map_zoom = 6
        else:
            highlight_pt = (float(filtered_df["lat"].mean()), float(filtered_df["lon"].mean()))
            map_zoom = 11

        map_col, insp_col = st.columns([3, 2])
        with map_col:
            if selected_view == t["map_view_peru"]:
                # Plot sampled pixels from all 4 cordilleras simultaneously
                all_frames = []
                for c_slug in CORDILLERA_OPTIONS.values():
                    c_p = CORDILLERAS_DATA_DIR / c_slug / f"{batch_kind}.parquet"
                    if c_p.exists():
                        c_meta = load_cluster_metadata(c_slug)
                        c_df, _, _ = predict_dataframe(
                            str(c_p), tuple(c_meta["features"]), c_meta["labels"], cordillera=c_slug
                        )
                        all_frames.append(c_df.sample(n=min(375, len(c_df)), random_state=42))
                map_input_df = pd.concat(all_frames, ignore_index=True) if all_frames else filtered_df
            else:
                map_input_df = filtered_df

            cluster_map, plotted_rows, total_filtered = build_cluster_map(
                map_input_df, cluster_labels, highlight_point=highlight_pt, zoom_start=map_zoom
            )
            if plotted_rows < total_filtered:
                st.caption(
                    t["showing_sample"].format(plotted=plotted_rows, total=total_filtered)
                )
            map_state = st_folium(
                cluster_map,
                use_container_width=True,
                height=500,
                returned_objects=["last_object_clicked", "last_clicked"],
            )

        if "last_cordillera" not in st.session_state:
            st.session_state["last_cordillera"] = cordillera_slug
            st.session_state["last_preset"] = selected_preset

        region_changed = (
            st.session_state["last_cordillera"] != cordillera_slug
            or st.session_state["last_preset"] != selected_preset
        )
        st.session_state["last_cordillera"] = cordillera_slug
        st.session_state["last_preset"] = selected_preset

        clicked = (map_state or {}).get("last_object_clicked") or (map_state or {}).get("last_clicked")
        if region_changed and highlight_pt is not None:
            inspect_lat, inspect_lon = highlight_pt
        elif clicked and "lat" in clicked and "lng" in clicked:
            inspect_lat, inspect_lon = float(clicked["lat"]), float(clicked["lng"])
        elif highlight_pt is not None:
            inspect_lat, inspect_lon = highlight_pt
        else:
            inspect_lat = float(filtered_df["lat"].mean())
            inspect_lon = float(filtered_df["lon"].mean())

        with insp_col:
            st.subheader(t["inspector_title"])
            st.caption(t["center_radius"].format(lat=inspect_lat, lon=inspect_lon))
            local_df = inspect_location_window(filtered_df, inspect_lat, inspect_lon)

            if not local_df.empty:
                st.success(t["aoi_mode_badge"])
                local_area = len(local_df) * pixel_area_km2
                dominant_cat = str(local_df["cluster_label"].mode().iloc[0])
                local_anom = int(local_df["is_anomaly"].sum()) if "is_anomaly" in local_df.columns else 0

                lc1, lc2 = st.columns(2)
                lc1.metric(t["local_pixels"], f"{len(local_df):,}", f"{local_area:.4f} km²")
                lc2.metric(t["local_anom"], f"{local_anom:,}", f"{t['dominant']}: {dominant_cat}")

                local_dist = (
                    local_df.groupby("cluster_label", as_index=False)
                    .size()
                    .rename(columns={"cluster_label": "Category", "size": "Pixels"})
                )
                local_dist["Area (km²)"] = (local_dist["Pixels"] * pixel_area_km2).round(4)

                local_chart = (
                    alt.Chart(local_dist)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        x=alt.X("Pixels:Q", title="Local Pixels"),
                        y=alt.Y("Category:N", sort="-x", title=None),
                        color=alt.Color("Category:N", scale=color_scale, legend=None),
                        tooltip=["Category", "Pixels", "Area (km²)"],
                    )
                )
                st.altair_chart(_style_chart(local_chart, height=180), width="stretch")
                st.dataframe(local_dist, width="stretch", hide_index=True)
                if sil_val is not None:
                    st.caption(
                        f"**{conf_label} ({conf_tier}):** Silhouette = `{sil_val:.4f}` | "
                        f"Davies-Bouldin = `{db_val:.4f}` | PCA 2D = `{pca_var * 100:.2f}%`"
                    )
            else:
                st.info(t["sim_mode_badge"])
                st.markdown(f"**{t['live_coord_title']}**")
                def_obs = {"ndsi": 0.35, "ndwi": 0.25, "delta_ndsi": -0.40, "delta_ndwi": 0.35}
                g_ndsi = st.slider("NDSI", -1.0, 1.0, float(def_obs["ndsi"]), 0.01, key=f"geo_ndsi_{cordillera_slug}")
                g_ndwi = st.slider("NDWI", -1.0, 1.0, float(def_obs["ndwi"]), 0.01, key=f"geo_ndwi_{cordillera_slug}")
                g_dndsi = st.slider("ΔNDSI", -2.0, 2.0, float(def_obs["delta_ndsi"]), 0.01, key=f"geo_dndsi_{cordillera_slug}")
                g_dndwi = st.slider("ΔNDWI", -2.0, 2.0, float(def_obs["delta_ndwi"]), 0.01, key=f"geo_dndwi_{cordillera_slug}")

                geo_pred = predict_single_observation(
                    {"ndsi": g_ndsi, "ndwi": g_ndwi, "delta_ndsi": g_dndsi, "delta_ndwi": g_dndwi},
                    feature_cols,
                    cluster_labels,
                    cordillera=cordillera_slug,
                )
                gc1, gc2 = st.columns(2)
                gc1.metric(t["pred_cat"], geo_pred["label"], f"Cluster {geo_pred['cluster']}")
                g_anom_txt = t["anom_detected"] if geo_pred["is_anomaly"] else t["anom_normal"]
                gc2.metric("Isolation Forest", g_anom_txt, f"Score: {geo_pred['anomaly_score']}")
                st.caption(
                    f"PCA 2D: `PC1={geo_pred['pca_1']}`, `PC2={geo_pred['pca_2']}` · "
                    f"{t['inference']}: `{geo_pred['source']}`"
                )

    # ------------------------------------------------------------------
    # TAB 2: Executive Altair Charts
    # ------------------------------------------------------------------
    with tab_charts:
        c_top1, c_top2 = st.columns([1, 1])
        with c_top1:
            st.subheader(t["cov_title"])
            metric_choice = st.radio(
                t["chart_metric"],
                options=["Area (km²)", "Pixels", "Share (%)"],
                horizontal=True,
            )
            cov_chart = (
                alt.Chart(summary_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X(f"{metric_choice}:Q", title=metric_choice),
                    y=alt.Y("Category:N", sort="-x", title=None),
                    color=alt.Color("Category:N", scale=color_scale, legend=None),
                    tooltip=["Category", "Pixels", "Share (%)", "Area (km²)"],
                )
            )
            st.altair_chart(_style_chart(cov_chart, height=270), width="stretch")

        with c_top2:
            st.subheader(t["batch_comp_title"])
            c_base_p = CORDILLERAS_DATA_DIR / cordillera_slug / "base.parquet"
            c_inc_p = CORDILLERAS_DATA_DIR / cordillera_slug / "incoming.parquet"
            if c_base_p.exists() and c_inc_p.exists():
                base_df, _, _ = predict_dataframe(
                    str(c_base_p), tuple(feature_cols), cluster_labels, cordillera=cordillera_slug
                )
                inc_df, _, _ = predict_dataframe(
                    str(c_inc_p), tuple(feature_cols), cluster_labels, cordillera=cordillera_slug
                )
                base_sum = summarize_clusters(base_df, pixel_area_km2)[
                    ["Category", "Share (%)"]
                ].assign(Batch="Base (2024)")
                inc_sum = summarize_clusters(inc_df, pixel_area_km2)[
                    ["Category", "Share (%)"]
                ].assign(Batch="Incoming (2026)")
                comp_long = pd.concat([base_sum, inc_sum], ignore_index=True)

                batch_chart = (
                    alt.Chart(comp_long)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Category:N", title=None),
                        y=alt.Y("Share (%):Q", title="Coverage (%)"),
                        color=alt.Color(
                            "Batch:N",
                            scale=alt.Scale(
                                domain=["Base (2024)", "Incoming (2026)"],
                                range=["#38bdf8", "#f97316"],
                            ),
                        ),
                        xOffset="Batch:N",
                        tooltip=["Category", "Batch", "Share (%)"],
                    )
                )
                st.altair_chart(_style_chart(batch_chart, height=295), width="stretch")
            else:
                st.info("Both Sample and Incoming datasets are needed for batch comparison.")

        st.divider()
        c_mid1, c_mid2 = st.columns([1, 1])
        with c_mid1:
            st.subheader(t["spec_title"])
            spec_long = summary_df.melt(
                id_vars=["Category"],
                value_vars=["Mean NDSI", "Mean NDWI", "Mean ΔNDSI", "Mean ΔNDWI"],
                var_name="Metric",
                value_name="Value",
            )
            spec_chart = (
                alt.Chart(spec_long)
                .mark_bar()
                .encode(
                    x=alt.X("Metric:N", title=None),
                    y=alt.Y("Value:Q", title="Mean Index / Delta"),
                    color=alt.Color("Category:N", scale=color_scale),
                    xOffset="Category:N",
                    tooltip=["Category", "Metric", "Value"],
                )
            )
            st.altair_chart(_style_chart(spec_chart, height=300), width="stretch")

        with c_mid2:
            st.subheader(t["anom_cat_title"])
            anom_chart = (
                alt.Chart(summary_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Category:N", title=None),
                    y=alt.Y("Anomalies:Q", title="Anomalous Pixels"),
                    color=alt.Color("Category:N", scale=color_scale, legend=None),
                    tooltip=["Category", "Anomalies", "Pixels"],
                )
            )
            st.altair_chart(_style_chart(anom_chart, height=300), width="stretch")

        st.subheader(t["disp_title"])
        scatter_sample = (
            filtered_df.sample(n=MAX_SCATTER_POINTS, random_state=42)
            if len(filtered_df) > MAX_SCATTER_POINTS
            else filtered_df
        )
        disp_chart = (
            alt.Chart(scatter_sample)
            .mark_circle(size=45, opacity=0.75)
            .encode(
                x=alt.X("ndsi:Q", title="NDSI (Snow/Ice Index)"),
                y=alt.Y("ndwi:Q", title="NDWI (Water/Lagoon Index)"),
                color=alt.Color("cluster_label:N", scale=color_scale, title="Category"),
                tooltip=["cluster_label", "ndsi", "ndwi", "delta_ndsi", "delta_ndwi"],
            )
        )
        st.altair_chart(_style_chart(disp_chart, height=340), width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: Unsupervised Models & Real-Time Pixel Simulator
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader(t["sim_title"])
        st.caption(t["sim_caption"])

        sim_col1, sim_col2 = st.columns([1, 1])
        with sim_col1:
            s_ndsi = st.slider("NDSI (Snow/Ice Index)", -1.0, 1.0, 0.35, 0.01)
            s_ndwi = st.slider("NDWI (Water/Lagoon Index)", -1.0, 1.0, 0.25, 0.01)
            s_d_ndsi = st.slider("ΔNDSI (Temporal Snow Change)", -2.0, 2.0, -0.45, 0.01)
            s_d_ndwi = st.slider("ΔNDWI (Temporal Water Change)", -2.0, 2.0, 0.40, 0.01)

        live_result = predict_single_observation(
            {
                "ndsi": s_ndsi,
                "ndwi": s_ndwi,
                "delta_ndsi": s_d_ndsi,
                "delta_ndwi": s_d_ndwi,
            },
            feature_cols,
            cluster_labels,
            cordillera=cordillera_slug,
        )

        with sim_col2:
            r1, r2 = st.columns(2)
            r1.metric(t["pred_cat"], live_result["label"], f"Cluster {live_result['cluster']}")
            anom_text = t["anom_detected"] if live_result["is_anomaly"] else t["anom_normal"]
            r2.metric("Isolation Forest", anom_text, f"Score: {live_result['anomaly_score']}")
            if sil_val is not None:
                m1, m2, m3 = st.columns(3)
                m1.metric(conf_label, conf_tier, f"Silhouette: {sil_val:.4f}")
                m2.metric("Davies-Bouldin", f"{db_val:.4f}", "< 1.0 optimal")
                m3.metric("PCA 2D Variance", f"{pca_var * 100:.2f}%", "4D -> 2D")
            st.info(
                f"**{t['inference']}:** `{live_result['source']}` · "
                f"**PCA 2D:** `PC1 = {live_result['pca_1']}`, `PC2 = {live_result['pca_2']}`"
            )

        st.divider()
        m_col1, m_col2 = st.columns([1, 1])
        with m_col1:
            st.subheader(t["pca_title"])
            if "pca_1" in filtered_df.columns and filtered_df["pca_1"].notna().any():
                pca_sample = (
                    filtered_df.sample(n=MAX_SCATTER_POINTS, random_state=42)
                    if len(filtered_df) > MAX_SCATTER_POINTS
                    else filtered_df
                )
                pca_chart = (
                    alt.Chart(pca_sample)
                    .mark_circle(size=42, opacity=0.75)
                    .encode(
                        x=alt.X("pca_1:Q", title="PC1 (47.8% var)"),
                        y=alt.Y("pca_2:Q", title="PC2 (41.8% var)"),
                        color=alt.Color("cluster_label:N", scale=color_scale, title="Category"),
                        tooltip=["cluster_label", "pca_1", "pca_2", "is_anomaly"],
                    )
                )
                st.altair_chart(_style_chart(pca_chart, height=340), width="stretch")
            else:
                st.info("Run `python src/train.py` to generate `models/pca_model.pkl`.")

        with m_col2:
            st.subheader(t["top_anom_title"])
            if "is_anomaly" in filtered_df.columns and filtered_df["is_anomaly"].any():
                anom_df = (
                    filtered_df[filtered_df["is_anomaly"]]
                    .sort_values("anomaly_score")
                    .head(15)
                )
                display_cols = [
                    c
                    for c in [
                        "lat",
                        "lon",
                        date_col,
                        "cluster_label",
                        "delta_ndsi",
                        "delta_ndwi",
                        "anomaly_score",
                    ]
                    if c in anom_df.columns
                ]
                st.dataframe(anom_df[display_cols], width="stretch", hide_index=True)
            else:
                st.info(t["no_anom"])

    # ------------------------------------------------------------------
    # TAB 4: Satellite Pipeline, MLflow & Export
    # ------------------------------------------------------------------
    with tab_mlops:
        st.subheader(t["s2_title"])
        scenes = meta.get("scenes", {})
        if scenes:
            scene_rows = [
                {
                    "Period": period.capitalize(),
                    "Date": info.get("fecha", "N/A"),
                    "Sentinel-2 Scene ID": info.get("id", "N/A"),
                    "Scene Cloud Cover (%)": round(float(info.get("nubes_escena", 0.0)) * 100, 3),
                    "Clean AOI Pixels (%)": round(
                        float(info.get("limpios_en_recorte", 0.0)) * 100, 1
                    ),
                }
                for period, info in scenes.items()
            ]
            st.dataframe(pd.DataFrame(scene_rows), width="stretch", hide_index=True)
        if meta.get("bbox_wgs84"):
            st.caption(f"Study Area Bounding Box (WGS84): `{meta['bbox_wgs84']}`")

        st.divider()
        st.subheader(t["mlflow_title"])
        ml_col1, ml_col2 = st.columns([1, 2])
        with ml_col1:
            mlflow_info = get_latest_mlflow_metrics()
            if mlflow_info and mlflow_info["metrics"]:
                st.markdown(f"**Latest Run ID:** `{mlflow_info['run_id']}`")
                st.markdown(f"**Run Status:** `{mlflow_info['status']}`")
                st.json(mlflow_info["metrics"])
            else:
                st.info("No MLflow runs found yet.")

        with ml_col2:
            k_metrics_df = find_report_csv("metricas_por_k.csv", cordillera=cordillera_slug)
            if k_metrics_df is not None:
                k_col1, k_col2 = st.columns(2)
                with k_col1:
                    elbow_chart = (
                        alt.Chart(k_metrics_df)
                        .mark_line(point=True, color="#38bdf8", strokeWidth=3)
                        .encode(
                            x=alt.X("k:O", title="Number of Clusters (k)"),
                            y=alt.Y("inertia:Q", title="Inertia (Elbow)"),
                            tooltip=["k", "inertia"],
                        )
                    )
                    st.altair_chart(_style_chart(elbow_chart, height=250), width="stretch")
                with k_col2:
                    sil_chart = (
                        alt.Chart(k_metrics_df)
                        .mark_line(point=True, color="#34d399", strokeWidth=3)
                        .encode(
                            x=alt.X("k:O", title="Number of Clusters (k)"),
                            y=alt.Y("silhouette:Q", title="Silhouette Score"),
                            tooltip=["k", "silhouette"],
                        )
                    )
                    st.altair_chart(_style_chart(sil_chart, height=250), use_container_width=True)

        full_summary_df = find_report_csv("resumen_clusters.csv", cordillera=cordillera_slug)
        if full_summary_df is not None:
            st.markdown(f"**{t['full_summary_title']}**")
            st.dataframe(full_summary_df, width="stretch", hide_index=True)

        all_datasets_df = find_report_csv("resumen_datasets.csv", cordillera=cordillera_slug)
        if all_datasets_df is not None:
            st.markdown("**Peru 4-Cordillera Dataset Summary (`resumen_datasets.csv`)**")
            st.dataframe(all_datasets_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader(t["export_title"])
        with st.expander(t["view_data"]):
            st.dataframe(filtered_df.head(5000), width="stretch")

        exp1, exp2 = st.columns(2)
        with exp1:
            st.download_button(
                label=t["dl_pred"],
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="andean_glacier_predictions.csv",
                mime="text/csv",
            )
        with exp2:
            st.download_button(
                label=t["dl_sum"],
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name="andean_glacier_cluster_summary.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
