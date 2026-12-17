"""Generate temporary mock datasets and baseline clustering models.

Contract for Andean Glacier Monitor (Cordillera Vilcanota):
- Columns: lat, lon, date, ndsi, ndwi, delta_ndsi, delta_ndwi
- lat in [-13.9, -13.7], lon in [-71.3, -71.1]
- ndsi, ndwi in [-1, 1]
- delta_ndsi, delta_ndwi in [-2, 2]
- date as YYYY-MM-DD string
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PATH = ROOT_DIR / "data" / "sample" / "glacier_features.parquet"
INCOMING_PATH = ROOT_DIR / "data" / "incoming" / "new_batch.parquet"
SCALER_PATH = ROOT_DIR / "models" / "scaler.pkl"
MODEL_PATH = ROOT_DIR / "models" / "kmeans_model.pkl"

COLUMNS = ["lat", "lon", "date", "ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]
FEATURE_COLS = ["ndsi", "ndwi", "delta_ndsi", "delta_ndwi"]

LAT_MIN, LAT_MAX = -13.9, -13.7
LON_MIN, LON_MAX = -71.3, -71.1


def _generate_pixels(
    n_rows: int,
    dates: list[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate Sentinel-2 glacier/lagoon feature rows across 4 land-cover regimes."""
    # Cluster prototypes: (ndsi, ndwi, delta_ndsi, delta_ndwi)
    # 0: stable glacier, 1: retreating ice, 2: glacial lagoon, 3: bare rock/moraine
    prototypes = np.array(
        [
            [0.75, -0.30, -0.05, 0.02],
            [0.30, 0.15, -0.45, 0.35],
            [-0.45, 0.70, -0.20, 0.50],
            [-0.55, -0.40, 0.00, -0.05],
        ]
    )
    scales = np.array([0.12, 0.12, 0.18, 0.18])

    regime_idx = rng.integers(0, len(prototypes), size=n_rows)
    features = prototypes[regime_idx] + rng.normal(0.0, scales, size=(n_rows, 4))

    ndsi = np.clip(features[:, 0], -1.0, 1.0)
    ndwi = np.clip(features[:, 1], -1.0, 1.0)
    delta_ndsi = np.clip(features[:, 2], -2.0, 2.0)
    delta_ndwi = np.clip(features[:, 3], -2.0, 2.0)

    lat = rng.uniform(LAT_MIN, LAT_MAX, size=n_rows)
    lon = rng.uniform(LON_MIN, LON_MAX, size=n_rows)
    date_values = np.resize(dates, n_rows)
    rng.shuffle(date_values)

    df = pd.DataFrame(
        {
            "lat": lat.round(6),
            "lon": lon.round(6),
            "date": pd.Series(date_values, dtype="object").astype(str),
            "ndsi": ndsi.round(4),
            "ndwi": ndwi.round(4),
            "delta_ndsi": delta_ndsi.round(4),
            "delta_ndwi": delta_ndwi.round(4),
        },
        columns=COLUMNS,
    )
    return df


def main() -> None:
    rng = np.random.default_rng(42)

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    INCOMING_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Sample dataset (~500 rows, 2 dates)
    df_sample = _generate_pixels(n_rows=500, dates=["2023-07-15", "2024-07-15"], rng=rng)
    df_sample.to_parquet(SAMPLE_PATH, index=False)

    # 2. Incoming batch (~150 rows, 1 more recent date)
    df_incoming = _generate_pixels(n_rows=150, dates=["2025-07-15"], rng=rng)
    df_incoming.to_parquet(INCOMING_PATH, index=False)

    # 3. Train StandardScaler and KMeans(n_clusters=4, random_state=42)
    X = df_sample[FEATURE_COLS]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=4, random_state=42)
    kmeans.fit(X_scaled)

    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(kmeans, MODEL_PATH)

    print(f"Saved sample dataset: {SAMPLE_PATH} ({len(df_sample)} rows)")
    print(f"Saved incoming batch: {INCOMING_PATH} ({len(df_incoming)} rows)")
    print(f"Saved scaler: {SCALER_PATH}")
    print(f"Saved KMeans model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
