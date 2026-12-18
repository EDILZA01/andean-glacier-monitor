"""Per-cordillera unsupervised training pipeline for Andean Glacier Monitor.

Improvements:
1. Uses full per-cordillera CSVs when available locally, else Parquet samples in data/.
2. Automatically selects k in {4, 5} per cordillera by maximizing Silhouette Score.
3. Post-hoc physical centroid naming (100% unsupervised fit, faithful centroid labels).
4. Logs metrics and parameters to MLflow (mlflow.db) when available.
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
FULL_CORDILLERAS_DIR = ROOT_DIR / "datasets_completos_por_cordillera"
CORDILLERAS_DATA_DIR = ROOT_DIR / "data" / "cordilleras"
SAMPLE_PARQUET_PATH = ROOT_DIR / "data" / "sample" / "glacier_features.parquet"
MODELS_DIR = ROOT_DIR / "models"
CORDILLERAS_MODELS_DIR = MODELS_DIR / "cordilleras"
MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"

FEATURE_COLS = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]


def _name_centroids_posthoc(raw_df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Assign interpretable physical labels post-hoc from learned centroid averages."""
    means = (
        pd.DataFrame(raw_df[FEATURE_COLS])
        .assign(cluster=labels)
        .groupby("cluster")[FEATURE_COLS]
        .mean()
    )

    remaining = set(int(c) for c in means.index.tolist())
    cluster_to_label: dict[int, str] = {}

    # 1. Stable Snow/Ice: highest mean NDSI (> 0.3)
    snow_id = int(means.loc[list(remaining), "ndsi"].idxmax())
    cluster_to_label[snow_id] = "Nieve/hielo estable"
    remaining.remove(snow_id)

    # 2. Glacial Retreat: most negative mean delta_ndsi (< -0.2)
    if remaining:
        retreat_id = int(means.loc[list(remaining), "delta_ndsi"].idxmin())
        if float(means.loc[retreat_id, "delta_ndsi"]) < -0.2:
            cluster_to_label[retreat_id] = "Retroceso glaciar"
            remaining.remove(retreat_id)

    # 3. Expanding Lagoon: only if centroid genuinely exhibits water + water gain
    if remaining:
        lagoon_id = int(means.loc[list(remaining), "ndwi"].idxmax())
        if float(means.loc[lagoon_id, "ndwi"]) > 0.0 and float(means.loc[lagoon_id, "delta_ndwi"]) > 0.0:
            cluster_to_label[lagoon_id] = "Laguna en expansión"
            remaining.remove(lagoon_id)

    # 4. Remaining clusters: bare rock vs damp/shadow rock
    if len(remaining) == 1:
        cid = next(iter(remaining))
        cluster_to_label[cid] = "Roca/suelo desnudo"
    elif len(remaining) > 1:
        # Lowest NDWI is dry rock; higher NDWI/transition is damp/shadow soil
        dry_id = int(means.loc[list(remaining), "ndwi"].idxmin())
        cluster_to_label[dry_id] = "Roca/suelo desnudo"
        remaining.remove(dry_id)
        for cid in sorted(remaining):
            cluster_to_label[cid] = "Roca/suelo húmedo"

    return {k: cluster_to_label[k] for k in sorted(cluster_to_label)}


def _log_to_mlflow(name: str, metrics: dict[str, float], k_selected: int, n_rows: int) -> None:
    """Log training metrics to local MLflow tracking DB if mlflow is installed."""
    if not MLFLOW_DB_PATH.exists():
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
        mlflow.set_experiment("andean-glacier-monitor")
        with mlflow.start_run(run_name=f"train-{name}"):
            mlflow.log_params({"cordillera": name, "k": k_selected, "n_rows": n_rows})
            mlflow.log_metrics(metrics)
    except Exception:
        pass


def train_cordillera(name: str, data_path: Path, out_dir: Path) -> None:
    """Train StandardScaler, auto-k KMeans, PCA(2), and IsolationForest for one cordillera."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path) if data_path.suffix == ".csv" else pd.read_parquet(data_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, out_dir / "scaler.pkl")

    # Deterministic 5,000-row sample for fast Silhouette model selection
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_scaled), size=min(5000, len(X_scaled)), replace=False)
    X_eval = X_scaled[sample_idx]

    best_k = 4
    best_sil = -1.0
    best_kmeans: KMeans | None = None
    best_labels: np.ndarray | None = None

    for k in (4, 5):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil_k = float(silhouette_score(X_eval, labels[sample_idx]))
        if sil_k > best_sil:
            best_sil = sil_k
            best_k = k
            best_kmeans = km
            best_labels = labels

    assert best_kmeans is not None and best_labels is not None
    joblib.dump(best_kmeans, out_dir / "kmeans_model.pkl")

    dbi = float(davies_bouldin_score(X_eval, best_labels[sample_idx]))
    chi = float(calinski_harabasz_score(X_eval, best_labels[sample_idx]))

    # PCA (2D)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_scaled)
    joblib.dump(pca, out_dir / "pca_model.pkl")
    ev = pca.explained_variance_ratio_

    # Isolation Forest
    iso_forest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    iso_forest.fit(X_scaled)
    joblib.dump(iso_forest, out_dir / "isolation_forest.pkl")

    # Post-hoc faithful centroid naming
    cluster_to_label = _name_centroids_posthoc(df, best_labels)
    mapping_path = out_dir / "cluster_mapping.json"
    mapping_data: dict = {}
    if mapping_path.exists():
        with mapping_path.open("r", encoding="utf-8") as fh:
            mapping_data = json.load(fh)
    mapping_data["k"] = best_k
    mapping_data["features"] = FEATURE_COLS
    mapping_data["cluster_to_label"] = {str(k): v for k, v in cluster_to_label.items()}
    mapping_data["quality_metrics"] = {
        "silhouette": round(best_sil, 4),
        "davies_bouldin": round(dbi, 4),
        "calinski_harabasz": round(chi, 2),
        "pca_variance": round(float(ev.sum()), 4),
    }
    mapping_data.setdefault("pixel_area_km2", 0.0004)
    mapping_data.setdefault("resolucion_m", 20)
    with mapping_path.open("w", encoding="utf-8") as fh:
        json.dump(mapping_data, fh, indent=2, ensure_ascii=False)

    _log_to_mlflow(
        name=name,
        metrics={
            "silhouette": round(best_sil, 4),
            "davies_bouldin": round(dbi, 4),
            "calinski_harabasz": round(chi, 2),
            "pca_variance": round(float(ev.sum()), 4),
        },
        k_selected=best_k,
        n_rows=len(df),
    )

    print(
        f"[{name}] rows={len(df):,} | best_k={best_k} | silhouette={best_sil:.4f} | "
        f"davies_bouldin={dbi:.4f} | PCA_var={ev.sum():.4f} | labels={cluster_to_label}"
    )


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    base_parquets = sorted(CORDILLERAS_DATA_DIR.glob("*/base.parquet"))

    if base_parquets:
        for parquet_path in base_parquets:
            name = parquet_path.parent.name
            full_csv = FULL_CORDILLERAS_DIR / name / f"dataset_base_completo_{name}.csv"
            source = full_csv if full_csv.exists() else parquet_path
            train_cordillera(name, source, CORDILLERAS_MODELS_DIR / name)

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
