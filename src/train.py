"""Full unsupervised training pipeline for Andean Glacier Monitor.

Trains and persists all 4 artifacts in scikit-learn:
1. StandardScaler (models/scaler.pkl)
2. KMeans(n_clusters=4) with semantic cluster-ID alignment (models/kmeans_model.pkl)
3. PCA(n_components=2) for 2D spectral projection (models/pca_model.pkl)
4. IsolationForest(contamination=0.05) for anomaly detection (models/isolation_forest.pkl)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
FULL_CSV_PATH = ROOT_DIR / "dataset_base_completo.csv"
SAMPLE_PARQUET_PATH = ROOT_DIR / "data" / "sample" / "glacier_features.parquet"
MODELS_DIR = ROOT_DIR / "models"

SCALER_PATH = MODELS_DIR / "scaler.pkl"
KMEANS_PATH = MODELS_DIR / "kmeans_model.pkl"
PCA_PATH = MODELS_DIR / "pca_model.pkl"
ISO_FOREST_PATH = MODELS_DIR / "isolation_forest.pkl"
MAPPING_PATH = MODELS_DIR / "cluster_mapping.json"

FEATURE_COLS = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]

# Canonical semantic IDs matching models/cluster_mapping.json
CANONICAL_LABELS = {
    0: "Roca/suelo desnudo",
    1: "Nieve/hielo estable",
    2: "Retroceso glaciar",
    3: "Laguna en expansión",
}


def _align_kmeans_labels(kmeans: KMeans, raw_df: pd.DataFrame, labels: np.ndarray) -> KMeans:
    """Reorder KMeans centroids so IDs 0..3 always match the canonical physical categories."""
    means = (
        pd.DataFrame(raw_df[FEATURE_COLS])
        .assign(raw_cluster=labels)
        .groupby("raw_cluster")[FEATURE_COLS]
        .mean()
    )

    remaining = set(means.index.tolist())
    # 1: Stable snow/ice -> highest mean NDSI
    snow_id = int(means.loc[list(remaining), "ndsi"].idxmax())
    remaining.remove(snow_id)
    # 2: Glacial retreat -> lowest (most negative) mean delta_ndsi
    retreat_id = int(means.loc[list(remaining), "delta_ndsi"].idxmin())
    remaining.remove(retreat_id)
    # 3: Expanding lagoon -> highest mean delta_ndwi
    lagoon_id = int(means.loc[list(remaining), "delta_ndwi"].idxmax())
    remaining.remove(lagoon_id)
    # 0: Bare rock/soil -> remaining cluster
    rock_id = int(next(iter(remaining)))

    order = [rock_id, snow_id, retreat_id, lagoon_id]
    kmeans.cluster_centers_ = kmeans.cluster_centers_[order].copy()
    return kmeans


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if FULL_CSV_PATH.exists():
        df = pd.read_csv(FULL_CSV_PATH)
        source_name = str(FULL_CSV_PATH.name)
    else:
        df = pd.read_parquet(SAMPLE_PARQUET_PATH)
        source_name = str(SAMPLE_PARQUET_PATH.relative_to(ROOT_DIR))

    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    # 1. Fit StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, SCALER_PATH)

    # 2. Fit KMeans(n_clusters=4) and align cluster IDs semantically
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(X_scaled)
    kmeans = _align_kmeans_labels(kmeans, df, raw_labels)
    aligned_labels = kmeans.predict(X_scaled)
    joblib.dump(kmeans, KMEANS_PATH)

    # Evaluate clustering quality on a deterministic 5,000-row sample
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_scaled), size=min(5000, len(X_scaled)), replace=False)
    sil = float(silhouette_score(X_scaled[sample_idx], aligned_labels[sample_idx]))
    dbi = float(davies_bouldin_score(X_scaled[sample_idx], aligned_labels[sample_idx]))
    chi = float(calinski_harabasz_score(X_scaled[sample_idx], aligned_labels[sample_idx]))

    # 3. Fit PCA(n_components=2)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_scaled)
    joblib.dump(pca, PCA_PATH)
    ev = pca.explained_variance_ratio_

    # 4. Fit IsolationForest(contamination=0.05)
    iso_forest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    iso_preds = iso_forest.fit_predict(X_scaled)
    joblib.dump(iso_forest, ISO_FOREST_PATH)
    anom_pct = float((iso_preds == -1).mean() * 100.0)

    # Update cluster_mapping.json cluster_to_label while preserving scene metadata
    mapping_data: dict = {}
    if MAPPING_PATH.exists():
        with MAPPING_PATH.open("r", encoding="utf-8") as fh:
            mapping_data = json.load(fh)
    mapping_data["k"] = 4
    mapping_data["features"] = FEATURE_COLS
    mapping_data["cluster_to_label"] = {str(k): v for k, v in CANONICAL_LABELS.items()}
    mapping_data.setdefault("pixel_area_km2", 0.0004)
    mapping_data.setdefault("resolucion_m", 20)
    with MAPPING_PATH.open("w", encoding="utf-8") as fh:
        json.dump(mapping_data, fh, indent=2, ensure_ascii=False)

    counts = pd.Series(aligned_labels).value_counts().sort_index().to_dict()
    print(f"Trained all 4 models on {source_name} ({len(df):,} rows)")
    print(f"KMeans cluster counts: {counts}")
    print(f"KMeans quality (n=5000 sample): silhouette={sil:.4f}, davies_bouldin={dbi:.4f}, calinski_harabasz={chi:.1f}")
    print(f"PCA explained variance: PC1={ev[0]:.4f}, PC2={ev[1]:.4f}, total={ev.sum():.4f}")
    print(f"IsolationForest anomaly rate: {anom_pct:.2f}%")


if __name__ == "__main__":
    main()
