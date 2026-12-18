"""Per-cordillera unsupervised training pipeline for Andean Glacier Monitor.

Trains and persists all 4 artifacts (StandardScaler, KMeans k=4, PCA 2D, IsolationForest)
for each Peruvian cordillera (vilcanota, blanca, huaytapallana, apolobamba), and syncs
models/ root with the primary Vilcanota baseline.
"""

import json
import shutil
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
CORDILLERAS_DATA_DIR = ROOT_DIR / "data" / "cordilleras"
SAMPLE_PARQUET_PATH = ROOT_DIR / "data" / "sample" / "glacier_features.parquet"
MODELS_DIR = ROOT_DIR / "models"
CORDILLERAS_MODELS_DIR = MODELS_DIR / "cordilleras"

FEATURE_COLS = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]

CANONICAL_LABELS = {
    0: "Roca/suelo desnudo",
    1: "Nieve/hielo estable",
    2: "Retroceso glaciar",
    3: "Laguna en expansión",
}


def _align_kmeans_labels(kmeans: KMeans, raw_df: pd.DataFrame, labels: np.ndarray) -> KMeans:
    """Reorder KMeans centroids so IDs 0..3 always match canonical physical categories."""
    means = (
        pd.DataFrame(raw_df[FEATURE_COLS])
        .assign(raw_cluster=labels)
        .groupby("raw_cluster")[FEATURE_COLS]
        .mean()
    )

    remaining = set(means.index.tolist())
    snow_id = int(means.loc[list(remaining), "ndsi"].idxmax())
    remaining.remove(snow_id)
    retreat_id = int(means.loc[list(remaining), "delta_ndsi"].idxmin())
    remaining.remove(retreat_id)
    lagoon_id = int(means.loc[list(remaining), "delta_ndwi"].idxmax())
    remaining.remove(lagoon_id)
    rock_id = int(next(iter(remaining)))

    order = [rock_id, snow_id, retreat_id, lagoon_id]
    kmeans.cluster_centers_ = kmeans.cluster_centers_[order].copy()
    return kmeans


def train_cordillera(name: str, parquet_path: Path, out_dir: Path) -> None:
    """Train StandardScaler, KMeans(4), PCA(2), and IsolationForest for one cordillera."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, out_dir / "scaler.pkl")

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(X_scaled)
    kmeans = _align_kmeans_labels(kmeans, df, raw_labels)
    aligned_labels = kmeans.predict(X_scaled)
    joblib.dump(kmeans, out_dir / "kmeans_model.pkl")

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_scaled), size=min(5000, len(X_scaled)), replace=False)
    sil = float(silhouette_score(X_scaled[sample_idx], aligned_labels[sample_idx]))
    dbi = float(davies_bouldin_score(X_scaled[sample_idx], aligned_labels[sample_idx]))
    chi = float(calinski_harabasz_score(X_scaled[sample_idx], aligned_labels[sample_idx]))

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_scaled)
    joblib.dump(pca, out_dir / "pca_model.pkl")
    ev = pca.explained_variance_ratio_

    iso_forest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    iso_forest.fit(X_scaled)
    joblib.dump(iso_forest, out_dir / "isolation_forest.pkl")

    mapping_path = out_dir / "cluster_mapping.json"
    mapping_data: dict = {}
    if mapping_path.exists():
        with mapping_path.open("r", encoding="utf-8") as fh:
            mapping_data = json.load(fh)
    mapping_data["k"] = 4
    mapping_data["features"] = FEATURE_COLS
    mapping_data["cluster_to_label"] = {str(k): v for k, v in CANONICAL_LABELS.items()}
    mapping_data.setdefault("pixel_area_km2", 0.0004)
    mapping_data.setdefault("resolucion_m", 20)
    with mapping_path.open("w", encoding="utf-8") as fh:
        json.dump(mapping_data, fh, indent=2, ensure_ascii=False)

    print(
        f"[{name}] rows={len(df):,} | silhouette={sil:.4f} | davies_bouldin={dbi:.4f} | "
        f"calinski_harabasz={chi:.1f} | PCA_var={ev.sum():.4f}"
    )


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    base_files = sorted(CORDILLERAS_DATA_DIR.glob("*/base.parquet"))

    if base_files:
        for parquet_path in base_files:
            name = parquet_path.parent.name
            train_cordillera(name, parquet_path, CORDILLERAS_MODELS_DIR / name)

        # Sync root models/ with Vilcanota as primary baseline
        primary_dir = CORDILLERAS_MODELS_DIR / "vilcanota"
        if primary_dir.exists():
            for fname in (
                "scaler.pkl",
                "kmeans_model.pkl",
                "pca_model.pkl",
                "isolation_forest.pkl",
                "cluster_mapping.json",
            ):
                src_file = primary_dir / fname
                if src_file.exists():
                    shutil.copy2(src_file, MODELS_DIR / fname)
    else:
        train_cordillera("default", SAMPLE_PARQUET_PATH, MODELS_DIR)


if __name__ == "__main__":
    main()
