# Andean Glacier Monitor

[![MLOps CI/CT](https://github.com/EDILZA01/andean-glacier-monitor/actions/workflows/mlops.yml/badge.svg)](https://github.com/EDILZA01/andean-glacier-monitor/actions/workflows/mlops.yml)

**Andean Glacier Monitor** is an end-to-end MLOps platform for monitoring glacial retreat and proglacial lagoon expansion across the Peruvian Andes using **Sentinel-2 L2A** satellite imagery (20 m × 20 m = `0.0004 km²/pixel`) and **unsupervised machine learning**.

- **Live Web App (Streamlit Cloud):** https://andean-glacier-monitor.streamlit.app
- **GitHub Repository:** https://github.com/EDILZA01/andean-glacier-monitor

---

## Study Areas (4 Peruvian Cordilleras)

| Cordillera | Full Training Pixels | Base Sample (2024) | Incoming Batch (2026) | Optimal `k` | Silhouette Score | PCA 2D Variance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vilcanota — Ausangate (Cusco)** | 439,575 | 100,000 | 50,000 | 4 | **0.6928** | 89.56% |
| **Blanca — Pastoruri (Áncash)** | 339,119 | 100,000 | 50,000 | 5 | **0.5449** | 88.78% |
| **Apolobamba — Ananea (Puno)** | 270,276 | 100,000 | 50,000 | 5 | **0.4969** | 87.32% |
| **Huaytapallana (Junín)** | 271,947 | 100,000 | 50,000 | 5 | **0.4967** | 87.72% |

---

## Unsupervised ML Pipeline (`src/train.py`)

Each pixel is represented by four spectral and temporal features (`ndsi`, `ndwi`, `delta_ndsi`, `delta_ndwi`) with no prior labels:
1. **`StandardScaler`**: normalizes spectral indices (`[-1, 1]`) and temporal deltas (`[-2, 2]`).
2. **`KMeans` (`k ∈ {4, 5}`)**: automatic `k` selection maximizing Silhouette Score, with *post-hoc* physical centroid naming (*Nieve/hielo estable*, *Retroceso glaciar*, *Laguna en expansión*, *Roca/suelo desnudo*, *Roca/suelo húmedo*).
3. **`PCA` (`n_components=2`)**: projects 4D spectral features into 2D (`87.3%–89.6%` variance retained).
4. **`IsolationForest` (`contamination=0.05`)**: flags the top 5% most extreme spectral-change anomalies.

---

## Project Structure

```text
andean-glacier-monitor/
├── .github/workflows/mlops.yml   # CI/CT pipeline (GitHub Actions)
├── .streamlit/config.toml        # Streamlit Cloud theme config
├── app/dashboard.py              # Interactive Streamlit + Folium + Altair UI (EN/ES)
├── src/
│   ├── __init__.py
│   ├── train.py                  # Multi-cordillera training + MLflow tracking
│   └── api.py                    # FastAPI inference service
├── data/
│   ├── cordilleras/<name>/       # base.parquet & incoming.parquet
│   ├── reports/<name>/           # metricas_por_k.csv & resumen_clusters.csv
│   ├── sample/glacier_features.parquet
│   └── incoming/new_batch.parquet
├── models/
│   ├── cordilleras/<name>/       # scaler, kmeans, pca, isolation_forest, cluster_mapping.json
│   └── *.pkl, cluster_mapping.json
├── mlruns/                       # MLflow tracking artifacts
├── scripts/
│   ├── create_mock_artifacts.py
│   └── start.sh
├── Dockerfile
├── docker-compose.yml
├── render.yaml
└── requirements.txt
```

---

## Quick Start

### 1. Local Execution
```bash
pip install -r requirements.txt

# Optional: retrain all models
python src/train.py

# Terminal 1: FastAPI backend (Swagger at http://localhost:8000/docs)
uvicorn src.api:app --reload

# Terminal 2: Streamlit dashboard (http://localhost:8501)
streamlit run app/dashboard.py
```

### 2. Docker Compose
```bash
docker compose up --build
```
- FastAPI: `http://localhost:8000` (`GET /health`, `GET /metadata`, `POST /predict`, `POST /predict-batch`)
- Streamlit: `http://localhost:8501`

---

## MLOps Automation (`.github/workflows/mlops.yml`)
- **Triggers:** `push` and `pull_request` to `main`, quarterly `schedule` (`0 6 1 */3 *`), and manual `workflow_dispatch`.
- **Quality Gate (Model Gating):** runs `python src/train.py`, enforces `silhouette_score >= 0.25`, and verifies syntax (`py_compile`) before approving changes.
