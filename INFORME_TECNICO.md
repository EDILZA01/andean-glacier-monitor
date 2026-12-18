# Informe Técnico — Andean Glacier Monitor

**Proyecto:** Monitoreo de Retroceso Glaciar y Lagunas Proglaciares en Riesgo con Aprendizaje No Supervisado y MLOps  
**Ámbito Geográfico:** Cordilleras del Perú — Vilcanota (Ausangate, Cusco), Blanca (Pastoruri, Áncash), Huaytapallana (Junín) y Apolobamba (Ananea, Puno)  
**Repositorio GitHub:** `https://github.com/EDILZA01/andean-glacier-monitor`  
**URL del Video de Exposición:** `[PEGAR AQUÍ LA URL DEL VIDEO GRABADO]`

---

## 1. Resumen Ejecutivo y Arquitectura del Producto

**Andean Glacier Monitor** es una plataforma MLOps de extremo a extremo que combina imágenes satelitales **Sentinel-2 L2A** (resolución espacial de 20 m × 20 m = `0.0004 km²/píxel`) con **aprendizaje automático no supervisado** para detectar cambios en cobertura glacial y expansión de lagunas proglaciares.

El sistema opera en dos capas desacopladas:
1. **Capa de Datos y Entrenamiento (`src/train.py`, `mlruns/`, `data/`):** ingestión de índices espectrales y cambios temporales (`ndsi`, `ndwi`, `delta_ndsi`, `delta_ndwi`), entrenamiento no supervisado por cordillera y registro de experimentos en MLflow.
2. **Capa de Servicio y Visualización (`src/api.py`, `app/dashboard.py`):** API REST en FastAPI para inferencia en tiempo real/lote y dashboard ejecutivo bilingüe (inglés por defecto) en Streamlit + Folium + Altair, con automatización CI/CT en GitHub Actions y soporte de contenedores Docker.

---

## 2. Dataset, Características, Entrenamiento y Evaluación de Modelos

### 2.1 Origen y Estructura del Dataset
Los datos provienen de escenas **Sentinel-2 L2A** de temporada seca (2022, 2024 y 2026) filtradas por nubes mediante la banda `SCL`. Cada registro representa un píxel georreferenciado sin etiquetas previas (*unlabeled*):

| Cordillera | Dataset Completo (filas) | Muestra Base (2024) | Lote Entrante (2026) |
| :--- | :---: | :---: | :---: |
| **Vilcanota (Cusco)** | 439,575 | 100,000 | 50,000 |
| **Blanca — Pastoruri (Áncash)** | 339,119 | 100,000 | 50,000 |
| **Huaytapallana (Junín)** | 271,947 | 100,000 | 50,000 |
| **Apolobamba — Ananea (Puno)** | 270,276 | 100,000 | 50,000 |
| **Total** | **1,320,917** | **400,000** | **200,000** |

**Variables de entrada (*features*):**
- `ndsi`: *Normalized Difference Snow Index* `[-1, 1]` (presencia de nieve/hielo).
- `ndwi`: *Normalized Difference Water Index* `[-1, 1]` (presencia de agua/lagunas).
- `delta_ndsi`: cambio temporal de `ndsi` entre fechas `[-2, 2]` (pérdida de cobertura glaciar).
- `delta_ndwi`: cambio temporal de `ndwi` entre fechas `[-2, 2]` (expansión hídrica).

### 2.2 Modelos No Supervisados e Hiperparámetros Optimizados (`src/train.py`)
1. **Estandarización (`StandardScaler`):** media `0` y varianza `1` por variable.
2. **Clustering Particionado (`KMeans`):**
   - Búsqueda automática del número de grupos `k ∈ {4, 5}` maximizando el **Silhouette Score** sobre muestra determinística (`random_state=42`, `n_init=10`).
   - Interpretación física *post-hoc* de los centroides aprendidos en `cluster_mapping.json`: `Nieve/hielo estable`, `Retroceso glaciar`, `Laguna en expansión`, `Roca/suelo desnudo` y `Roca/suelo húmedo`.
3. **Reducción de Dimensiones (`PCA`):** `n_components=2`, `random_state=42`, para proyectar el espacio 4D a 2D (`PC1`, `PC2`).
4. **Detección de Anomalías (`IsolationForest`):** `contamination=0.05`, `random_state=42`, para aislar el 5% de píxeles con cambios espectrales más extremos.

### 2.3 Métricas de Evaluación Obtenidas
| Cordillera | `k` óptimo | Silhouette Score | Davies-Bouldin | Varianza PCA 2D | Tasa Anomalías |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vilcanota** | 4 | **0.6928** | 0.5903 | 89.56% | 5.00% |
| **Blanca (Pastoruri)** | 5 | **0.5449** | 0.6674 | 88.78% | 5.00% |
| **Apolobamba** | 5 | **0.4969** | 0.7598 | 87.32% | 5.00% |
| **Huaytapallana** | 5 | **0.4967** | 0.7639 | 87.72% | 5.00% |
| **Promedio Global** | — | **0.5578** | **0.6954** | **88.35%** | **5.00%** |

---

## 3. Herramientas, Plataformas y Organización del Código Fuente

### 3.1 Stack Tecnológico (Equipo TI)
- **Lenguaje y Entorno:** Python 3.11 / 3.13 (`requirements.txt`).
- **ML y Trazabilidad:** `scikit-learn`, `joblib`, `pandas`, `pyarrow`, `mlflow`.
- **Backend API:** `fastapi`, `uvicorn`, `pydantic`, `requests`.
- **Frontend Interactivo:** `streamlit`, `folium`, `streamlit-folium`, `altair`.
- **Contenedores y CI/CD:** `Dockerfile` (`python:3.11-slim`), `docker-compose.yml`, `render.yaml`, `.streamlit/config.toml`, GitHub Actions (`.github/workflows/mlops.yml`).

### 3.2 Estructura del Código Fuente
```text
andean-glacier-monitor/
├── .github/workflows/mlops.yml   # Pipeline CI/CT (GitHub Actions)
├── .streamlit/config.toml        # Tema y configuración Streamlit Cloud
├── app/dashboard.py              # Frontend ejecutivo (inglés/español)
├── src/
│   ├── __init__.py
│   ├── train.py                  # Entrenamiento reproducible + MLflow
│   └── api.py                    # API REST FastAPI
├── data/
│   ├── cordilleras/<nombre>/     # Parquets base (2024) e incoming (2026)
│   ├── reports/                  # Métricas por k y resúmenes por cordillera
│   ├── sample/glacier_features.parquet
│   └── incoming/new_batch.parquet
├── models/
│   ├── cordilleras/<nombre>/     # scaler.pkl, kmeans_model.pkl, pca_model.pkl, isolation_forest.pkl, cluster_mapping.json
│   └── *.pkl, cluster_mapping.json
├── mlruns/                       # Artefactos y experimentos MLflow
├── scripts/
│   ├── create_mock_artifacts.py  # Generador de respaldo para entornos sin datos
│   └── start.sh                  # Arranque combinado en contenedor
├── Dockerfile
├── docker-compose.yml
├── render.yaml
└── requirements.txt
```

---

## 4. Despliegue Inicial y Puesta en Producción

### 4.1 Consideraciones de Despliegue Inicial
1. **Dependencias:** instalar exactamente `pip install -r requirements.txt`.
2. **Artefactos requeridos:** verificar presencia de `data/cordilleras/*/base.parquet` y `models/cordilleras/*/*.pkl` (si faltan en un entorno nuevo, ejecutar `python src/train.py` o `python scripts/create_mock_artifacts.py`).
3. **Resiliencia Backend-Frontend:** `app/dashboard.py` consulta la variable de entorno `API_URL` (por defecto `http://localhost:8000`); si la API no responde, activa automáticamente el modo *Local Fallback* cargando los `.pkl` desde `models/`.
4. **Puertos:** `8000` para FastAPI (`/health`, `/metadata`, `/predict`, `/predict-batch`, `/docs`) y `8501` para Streamlit.

### 4.2 Modos de Despliegue Soportados
- **Local:** `uvicorn src.api:app --host 127.0.0.1 --port 8000` y `streamlit run app/dashboard.py --server.port 8501`.
- **Contenedores (`docker-compose.yml`):** servicio `api` con *healthcheck* a `/health` y servicio `dashboard` dependiente de `api` sano con `API_URL=http://api:8000`.
- **Nube Gratuita:** Dashboard en **Streamlit Community Cloud** (`app/dashboard.py`) y API en **Render** (`render.yaml`).

---

## 5. Flujos de Mantenimiento e Integración Continua (MLOps)

El archivo `.github/workflows/mlops.yml` automatiza el ciclo **CI/CT** mediante el job `prepare-and-validate`:

1. **Disparadores (*Triggers*):**
   - `push` y `pull_request` hacia `main` (Integración Continua).
   - `schedule` cron trimestral `0 6 1 */3 *` (Mantenimiento / Reentrenamiento periódico).
   - `workflow_dispatch` manual con input opcional `batch_file` (demostración en vivo).
2. **Pasos del Pipeline:**
   - Configura Python 3.11 e instala `requirements.txt`.
   - Verifica la existencia de los `.parquet`, `.pkl` y `cluster_mapping.json` (genera respaldo solo si faltan).
   - Ejecuta `python src/train.py` para reentrenar modelos y actualizar artefactos.
   - **Model Gating:** calcula el `silhouette_score` sobre muestra de validación y **aborta el pipeline (`sys.exit(1)`) si es menor a `0.25`**.
   - **Validación de Código:** ejecuta `python -m py_compile src/api.py app/dashboard.py`.
3. **Despliegue Continuo (CD):** bloque `build-and-push-docker` preparado en el workflow para construir y publicar la imagen Docker tras aprobar el *model gating*.

---

## 6. Guion para la Exposición Técnica (20–25 min)

1. **Contexto y Funcionamiento en Inglés (6 min):** mostrar el dashboard en `English`, cambiar entre las 4 cordilleras, usar **Vista Nacional del Perú**, hacer clic en un punto del mapa (*Location Inspector*), probar el simulador en tiempo real y mostrar Swagger (`/docs`).
2. **Datos, Entrenamiento y Métricas (5 min):** explicar las 4 *features*, la optimización automática de `k ∈ {4, 5}`, `PCA 2D`, `Isolation Forest` y las métricas de confianza (`Silhouette 0.6928` en Vilcanota, `0.5578` promedio).
3. **Despliegue (4 min):** mostrar `Dockerfile`, `docker-compose.yml`, `render.yaml` y la app desplegada/corriendo.
4. **Pipelines y Pruebas de Mantenimiento e IC (5–7 min):** abrir GitHub **Actions**, explicar los 3 triggers (`push`, cron trimestral, `workflow_dispatch`), el *model gating* (`>= 0.25`) y ejecutar un **`Run workflow`** en vivo para demostrar que pasa en verde.
