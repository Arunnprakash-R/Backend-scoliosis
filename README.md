# Sicilosis Quantum-Hybrid Scoliosis Intelligence Platform

Sicilosis is a dual-path FastAPI backend for scoliosis screening and reporting.

- Back photo path: cellphone photo analyzed with a Roboflow ensemble across object detection, classification, and keypoint detection.
- X-ray path: clinical x-ray routed into your custom quantum-hybrid deep learning pipeline under `models/`.
- Survey path: ScoliScreen-style intake that creates a `session_id` and anchors the rest of the workflow.
- Reporting path: premium PDF output with English and Tamil support.

## Architecture

```mermaid
flowchart LR
    A[Survey] --> B[Session Store]
    C[Back Photo Upload] --> D[OpenCV Preprocess]
    D --> E[Roboflow Object Detection: dgqy2]
    D --> F[Roboflow Classification: myka6]
    D --> G[Roboflow Keypoint Detection: 7bemw]
    E --> H[Multi-Model Ensemble Score]
    F --> H
    G --> H
    I[X-ray Upload] --> J[Custom Quantum-Hybrid Models in /models]
    J --> K[Cobb Angle + Clinical Summary]
    H --> L[Session Results]
    K --> L
    B --> L
    L --> M[PDF Report]
```

## Project Layout

```text
sicilosis-backend/
├── app/
│   ├── main.py
│   ├── core/
│   ├── routers/
│   ├── schemas/
│   ├── services/
│   └── utils/
├── models/
├── temp/
├── docker/
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── README.md
└── tests/
```

## Environment

Copy `.env.example` to `.env` and set your values.

Key variables:

- `ROBOFLOW_API_KEY`: required for live Roboflow inference.
- `ROBOFLOW_OBJECT_MODEL`: `scoliosis-dgqy2/1`
- `ROBOFLOW_CLASSIFICATION_MODEL`: `scoliosis-myka6/1`
- `ROBOFLOW_KEYPOINT_MODEL`: `scoliosis-detection-7bemw/1`
- `XRAY_MODEL_ENTRYPOINT`: optional dotted module path if your x-ray pipeline lives outside the default auto-detected `models/` modules.
- `PDF_FONT_PATH`: optional Unicode TTF path for Tamil rendering.

## Roboflow Integration Guide

The back photo path uses all three Roboflow models in parallel:

- Object detection: `scoliosis-dgqy2/1`
- Classification: `scoliosis-myka6/1`
- Keypoint detection: `scoliosis-detection-7bemw/1`

The backend combines their outputs into a `Multi-Model Roboflow Ensemble` and calculates:

- `ensemble_score`
- `asymmetry_score`
- `quantum_confidence_score`
- `risk_level`

If `ROBOFLOW_API_KEY` is missing, the back photo endpoint will return a clear configuration error instead of failing silently.

## X-ray Integration Guide

Drop your existing x-ray code into the `models/` folder. The service auto-detects these modules:

- `models.inference`
- `models.xray_inference`
- `models.diagnose`

It will call one of these functions if present:

- `analyze_xray`
- `predict`
- `run`
- `infer`
- `main`

No changes to your model code are required if one of those entrypoints already exists.

## Local Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Docker Desktop Run

Use Docker Desktop with Linux containers enabled.

```bash
docker compose up --build
```

If port 8000 is already in use on your machine, set `HOST_PORT=8001` in `.env` or export it before starting Compose.

Notes:

- The Dockerfile uses BuildKit cache mounts to speed up repeat installs.
- `.dockerignore` keeps the build context small so Docker Desktop is faster on Windows.
- The `docker-compose.yml` file includes an HTTP healthcheck for `/health`.

## Render Deployment

1. Push the repo to GitHub.
2. Create a new Web Service on Render.
3. Select the repository.
4. Use Docker deploy.
5. Add environment variables from `.env.example`.
6. Set the health check path to `/health`.
7. Deploy.

The included `Dockerfile` and `docker-compose.yml` are ready for container deployment.

## Hackathon Demo Script

### 1. Health check

```bash
curl http://127.0.0.1:8000/health
```

### 2. Submit survey

```bash
curl -X POST http://127.0.0.1:8000/api/survey/submit \
  -H "Content-Type: application/json" \
  -d '{
    "age": 16,
    "gender": "female",
    "pain_level": 4,
    "family_history": true,
    "shoulder_imbalance_observed": true,
    "waist_asymmetry_observed": false,
    "rib_prominence_observed": false,
    "posture_concern": true,
    "sports_participation": false,
    "growth_spurt_recent": true,
    "notes": "School screening"
  }'
```

Copy the returned `session_id`.

### 3. Analyze back photo

```bash
curl -X POST http://127.0.0.1:8000/api/analyze/backphoto \
  -F "session_id=YOUR_SESSION_ID" \
  -F "image=@backphoto.jpg"
```

### 4. Analyze x-ray

```bash
curl -X POST http://127.0.0.1:8000/api/analyze/xray \
  -F "session_id=YOUR_SESSION_ID" \
  -F "image=@xray.png"
```

### 5. Fetch combined results

```bash
curl http://127.0.0.1:8000/api/results/YOUR_SESSION_ID
```

### 6. Generate PDF report

```bash
curl -X POST http://127.0.0.1:8000/api/report/generate \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "YOUR_SESSION_ID",
    "include_tamil": true,
    "title": "Sicilosis Quantum-Hybrid Scoliosis Report"
  }'
```

Then download:

```bash
curl -O http://127.0.0.1:8000/api/report/download/YOUR_SESSION_ID
```

## Notes

- Temporary uploads are stored under `temp/` and cleaned up automatically.
- Reports are written to `reports/`.
- If the x-ray pipeline is not present, the backend returns a transparent demo-mode response so the rest of the workflow remains usable.
# Backend-scoliosis