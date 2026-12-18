"""FastAPI inference service for Andean Glacier Monitor."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

SCALER_PATH = MODELS_DIR / "scaler.pkl"
MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
PCA_PATH = MODELS_DIR / "pca_model.pkl"
ISO_FOREST_PATH = MODELS_DIR / "isolation_forest.pkl"
MAPPING_PATH = MODELS_DIR / "cluster_mapping.json"
CORDILLERAS_MODELS_DIR = MODELS_DIR / "cordilleras"

DEFAULT_SAMPLE_PATH = "data/sample/glacier_features.parquet"
DEFAULT_INCOMING_PATH = "data/incoming/new_batch.parquet"

DEFAULT_FEATURE_COLS: list[str] = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]
DEFAULT_PIXEL_AREA_KM2 = 0.0004  # Sentinel-2 20m x 20m pixel = 400 m^2 = 0.0004 km^2

DEFAULT_CLUSTER_LABELS: dict[int, str] = {
    0: "Bare Rock/Soil",
    1: "Stable Snow/Ice",
    2: "Glacial Retreat",
    3: "Expanding Lagoon",
}


def _is_alert_label(label: str) -> bool:
    """Identify high-risk retreat or expanding lagoon labels in English or Spanish."""
    lowered = label.lower()
    return any(keyword in lowered for keyword in ("retreat", "retroceso", "lagoon", "laguna"))


class ModelRegistry:
    """Holds loaded ML artifacts, cluster mapping, and startup load error state."""

    def __init__(self) -> None:
        self.scaler: Any = None
        self.kmeans: Any = None
        self.pca: Any = None
        self.iso_forest: Any = None
        self.cluster_labels: dict[int, str] = dict(DEFAULT_CLUSTER_LABELS)
        self.feature_cols: list[str] = list(DEFAULT_FEATURE_COLS)
        self.pixel_area_km2: float = DEFAULT_PIXEL_AREA_KM2
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self.scaler is not None and self.kmeans is not None

    @property
    def pca_loaded(self) -> bool:
        return self.pca is not None

    @property
    def anomaly_loaded(self) -> bool:
        return self.iso_forest is not None

    def _load_mapping(self) -> None:
        """Load cluster_mapping.json if present, otherwise retain defaults."""
        if not MAPPING_PATH.exists():
            self.cluster_labels = dict(DEFAULT_CLUSTER_LABELS)
            self.feature_cols = list(DEFAULT_FEATURE_COLS)
            self.pixel_area_km2 = DEFAULT_PIXEL_AREA_KM2
            return

        with MAPPING_PATH.open("r", encoding="utf-8") as fh:
            mapping_data = json.load(fh)

        raw_labels = mapping_data.get("cluster_to_label", {})
        if raw_labels:
            self.cluster_labels = {int(k): str(v) for k, v in raw_labels.items()}
        self.feature_cols = list(mapping_data.get("features", DEFAULT_FEATURE_COLS))
        self.pixel_area_km2 = float(mapping_data.get("pixel_area_km2", DEFAULT_PIXEL_AREA_KM2))

    def load(self) -> None:
        """Load scaler, KMeans model, and cluster mapping without crashing on missing files."""
        missing = [str(p) for p in (SCALER_PATH, MODEL_PATH) if not p.exists()]
        if missing:
            self.scaler = None
            self.kmeans = None
            self.load_error = f"Missing model artifact(s): {', '.join(missing)}"
            return

        try:
            self.scaler = joblib.load(SCALER_PATH)
            self.kmeans = joblib.load(MODEL_PATH)
            self.pca = joblib.load(PCA_PATH) if PCA_PATH.exists() else None
            self.iso_forest = joblib.load(ISO_FOREST_PATH) if ISO_FOREST_PATH.exists() else None
            self._load_mapping()
            self.load_error = None
        except Exception as exc:  # pragma: no cover - defensive load guard
            self.scaler = None
            self.kmeans = None
            self.pca = None
            self.iso_forest = None
            self.load_error = f"Failed to load model artifacts: {exc}"


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load ML artifacts when the application starts."""
    registry.load()
    yield


app = FastAPI(
    title="Andean Glacier Monitor API",
    description="Unsupervised Sentinel-2 monitoring for glacial retreat and high-risk lagoons.",
    version="0.2.0",
    lifespan=lifespan,
)


class ObservationInput(BaseModel):
    """Single pixel observation for Sentinel-2 glacier/lagoon clustering."""

    ndsi: float = Field(..., ge=-1.0, le=1.0, description="Normalized Difference Snow Index [-1, 1]")
    ndwi: float = Field(..., ge=-1.0, le=1.0, description="Normalized Difference Water Index [-1, 1]")
    delta_ndsi: float = Field(..., ge=-2.0, le=2.0, description="Temporal NDSI change [-2, 2]")
    delta_ndwi: float = Field(..., ge=-2.0, le=2.0, description="Temporal NDWI change [-2, 2]")


class PredictRequest(BaseModel):
    """Batch of pixel observations for real-time prediction."""

    cordillera: str = Field(
        default="vilcanota",
        description="Target cordillera model (vilcanota, blanca, huaytapallana, apolobamba).",
    )
    observations: list[ObservationInput] = Field(..., min_length=1)


class PredictionItem(BaseModel):
    """Predicted cluster ID, label, optional PCA coordinates, and anomaly flag."""

    cluster: int
    label: str
    pca_1: float | None = None
    pca_2: float | None = None
    is_anomaly: bool = False
    anomaly_score: float | None = None


class PredictResponse(BaseModel):
    """Response payload for POST /predict."""

    count: int
    predictions: list[PredictionItem]


class BatchPredictRequest(BaseModel):
    """Request payload for POST /predict-batch."""

    cordillera: str = Field(
        default="vilcanota",
        description="Target cordillera model (vilcanota, blanca, huaytapallana, apolobamba).",
    )
    file_path: str = Field(
        default=DEFAULT_SAMPLE_PATH,
        description="Relative path or filename of a .parquet file inside data/.",
    )
    alert_threshold_pct: float = Field(
        default=25.0,
        ge=0.0,
        le=100.0,
        description="Percentage threshold for Glacial Retreat or Expanding Lagoon alerts.",
    )


class ClusterSummary(BaseModel):
    """Per-cluster pixel count, share, and estimated area."""

    cluster: int
    label: str
    count: int
    percentage: float
    area_km2: float


class BatchPredictResponse(BaseModel):
    """Summary response payload for POST /predict-batch."""

    file_path: str
    total_pixels: int
    total_area_km2: float
    anomaly_count: int
    anomaly_percentage: float
    alert: bool
    alert_threshold_pct: float
    alert_reasons: list[str]
    clusters: list[ClusterSummary]


def _require_models() -> tuple[Any, Any]:
    """Ensure models are loaded or raise a clear 503 error."""
    if not registry.is_loaded:
        detail = registry.load_error or "Model artifacts are not loaded."
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Models unavailable. {detail}",
        )
    return registry.scaler, registry.kmeans


def _resolve_parquet_path(raw_path: str) -> Path:
    """Resolve a parquet path strictly inside the data/ directory."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    elif candidate.parts and candidate.parts[0] == "data":
        resolved = (ROOT_DIR / candidate).resolve()
    else:
        resolved = (DATA_DIR / candidate).resolve()

    if not resolved.is_relative_to(DATA_DIR.resolve()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="file_path must point inside the data/ directory.",
        )
    if resolved.suffix.lower() != ".parquet":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .parquet files are supported.",
        )
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Parquet file not found: {raw_path}",
        )
    return resolved


def _get_cordillera_artifacts(cordillera: str) -> tuple[Any, Any, Any | None, Any | None, dict[int, str]]:
    """Load specialized cordillera artifacts if available, otherwise return primary registry."""
    slug = cordillera.strip().lower()
    c_dir = CORDILLERAS_MODELS_DIR / slug
    if slug and c_dir.exists() and (c_dir / "scaler.pkl").exists() and (c_dir / "kmeans_model.pkl").exists():
        scaler = joblib.load(c_dir / "scaler.pkl")
        kmeans = joblib.load(c_dir / "kmeans_model.pkl")
        pca = joblib.load(c_dir / "pca_model.pkl") if (c_dir / "pca_model.pkl").exists() else None
        iso = joblib.load(c_dir / "isolation_forest.pkl") if (c_dir / "isolation_forest.pkl").exists() else None
        labels = dict(registry.cluster_labels)
        map_path = c_dir / "cluster_mapping.json"
        if map_path.exists():
            with map_path.open("r", encoding="utf-8") as fh:
                raw_labels = json.load(fh).get("cluster_to_label", {})
            if raw_labels:
                labels = {int(k): str(v) for k, v in raw_labels.items()}
        return scaler, kmeans, pca, iso, labels

    scaler, kmeans = _require_models()
    return scaler, kmeans, registry.pca, registry.iso_forest, registry.cluster_labels


def _predict_dataframe(
    df: pd.DataFrame,
    cordillera: str = "vilcanota",
) -> tuple[list[int], list[tuple[float | None, float | None]], list[bool], list[float | None], dict[int, str]]:
    """Scale features and run KMeans clustering, PCA projection, and Isolation Forest."""
    scaler, kmeans, pca, iso_forest, labels = _get_cordillera_artifacts(cordillera)
    features = df[registry.feature_cols].to_numpy()
    scaled = scaler.transform(features)

    scaled_km = (
        scaled.astype(kmeans.cluster_centers_.dtype, copy=False)
        if hasattr(kmeans, "cluster_centers_")
        else scaled
    )
    clusters = [int(c) for c in kmeans.predict(scaled_km)]

    if pca is not None:
        coords = pca.transform(scaled)
        pca_coords: list[tuple[float | None, float | None]] = [
            (round(float(row[0]), 4), round(float(row[1]), 4)) for row in coords
        ]
    else:
        pca_coords = [(None, None)] * len(clusters)

    if iso_forest is not None:
        iso_preds = iso_forest.predict(scaled)
        iso_scores = iso_forest.decision_function(scaled)
        anomalies = [bool(p == -1) for p in iso_preds]
        scores: list[float | None] = [round(float(s), 4) for s in iso_scores]
    else:
        anomalies = [False] * len(clusters)
        scores = [None] * len(clusters)

    return clusters, pca_coords, anomalies, scores, labels


@app.get("/")
def root() -> dict[str, Any]:
    """Return service overview and available API endpoints."""
    return {
        "service": "Andean Glacier Monitor API",
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "metadata": "GET /metadata",
            "predict": "POST /predict",
            "predict_batch": "POST /predict-batch",
        },
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health, model load status, and expected cluster count."""
    expected_clusters = (
        int(registry.kmeans.n_clusters)
        if registry.is_loaded
        else len(registry.cluster_labels)
    )
    response: dict[str, Any] = {
        "status": "ok",
        "models_loaded": registry.is_loaded,
        "pca_loaded": registry.pca_loaded,
        "anomaly_model_loaded": registry.anomaly_loaded,
        "expected_clusters": expected_clusters,
    }
    if registry.load_error:
        response["detail"] = registry.load_error
    return response


@app.get("/metadata")
def get_metadata() -> dict[str, Any]:
    """Return required feature names, cluster label mapping, and default data paths."""
    return {
        "features": registry.feature_cols,
        "cluster_labels": registry.cluster_labels,
        "default_data_paths": {
            "sample": DEFAULT_SAMPLE_PATH,
            "incoming": DEFAULT_INCOMING_PATH,
        },
        "pixel_area_km2": registry.pixel_area_km2,
        "mapping_loaded_from_file": MAPPING_PATH.exists(),
        "pca_explained_variance_ratio": (
            [round(float(v), 4) for v in registry.pca.explained_variance_ratio_]
            if registry.pca_loaded
            else None
        ),
        "anomaly_model": "IsolationForest(contamination=0.05)" if registry.anomaly_loaded else None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict cluster IDs and labels for a list of pixel observations."""
    df = pd.DataFrame(
        [obs.model_dump() for obs in payload.observations],
        columns=registry.feature_cols,
    )
    clusters, pca_coords, anomalies, scores, labels = _predict_dataframe(
        df, cordillera=payload.cordillera
    )
    predictions = [
        PredictionItem(
            cluster=c,
            label=labels.get(c, f"Cluster {c}"),
            pca_1=pc[0],
            pca_2=pc[1],
            is_anomaly=anom,
            anomaly_score=score,
        )
        for c, pc, anom, score in zip(clusters, pca_coords, anomalies, scores)
    ]
    return PredictResponse(count=len(predictions), predictions=predictions)


@app.post("/predict-batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    """Run batch inference on a .parquet file inside data/ and return an area/risk summary."""
    parquet_path = _resolve_parquet_path(payload.file_path)
    df = pd.read_parquet(parquet_path)

    missing_cols = [col for col in registry.feature_cols if col not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Parquet file is missing required columns: {missing_cols}",
        )
    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Parquet file contains zero rows.",
        )

    clusters, _, anomalies, _, labels = _predict_dataframe(df, cordillera=payload.cordillera)
    total_pixels = len(clusters)
    anomaly_count = sum(1 for a in anomalies if a)
    anomaly_percentage = round((anomaly_count / total_pixels) * 100.0, 2)
    counts = pd.Series(clusters).value_counts().to_dict()

    summaries: list[ClusterSummary] = []
    alert_reasons: list[str] = []

    for cluster_id in sorted(labels):
        label = labels[cluster_id]
        count = int(counts.get(cluster_id, 0))
        pct = round((count / total_pixels) * 100.0, 2)
        area_km2 = round(count * registry.pixel_area_km2, 4)

        summaries.append(
            ClusterSummary(
                cluster=cluster_id,
                label=label,
                count=count,
                percentage=pct,
                area_km2=area_km2,
            )
        )

        if _is_alert_label(label) and pct > payload.alert_threshold_pct:
            alert_reasons.append(
                f"{label} reached {pct:.2f}% (threshold: {payload.alert_threshold_pct:.2f}%)"
            )

    return BatchPredictResponse(
        file_path=str(parquet_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        total_pixels=total_pixels,
        total_area_km2=round(total_pixels * registry.pixel_area_km2, 4),
        anomaly_count=anomaly_count,
        anomaly_percentage=anomaly_percentage,
        alert=len(alert_reasons) > 0,
        alert_threshold_pct=payload.alert_threshold_pct,
        alert_reasons=alert_reasons,
        clusters=summaries,
    )
