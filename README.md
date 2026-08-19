# HR Analytics — Job Change Predictor (FastAPI)

Production-ready FastAPI deployment of the XGBoost classifier trained in
`GenSparkV1.ipynb`. The preprocessing pipeline mirrors the notebook 1:1
(same imputers, ordinal categories, one-hot encoder, dropped columns).

## 1. Layout

```
deploy/
├── app/
│   ├── __init__.py
│   ├── main.py             # FastAPI app + endpoints
│   ├── models.py           # Pydantic request/response models
│   ├── preprocessing.py    # fit_ / transform_preprocessing (matches notebook)
│   └── schema.py           # allowed values, rank maps, column lists
├── artifacts/
│   └── model_bundle.joblib # produced by train.py (model + preprocessor + metrics)
├── tests/
│   └── test_smoke.py
├── train.py                # trains XGBoost + persists bundle
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 2. Local run

```bash
# 2.1 – install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2.2 – train (writes artifacts/model_bundle.joblib)
python train.py --csv aug_train.csv --out artifacts/model_bundle.joblib
# quick smoke build:  python train.py --csv aug_train.csv --quick

# 2.3 – serve
uvicorn app.main:app --host 0.0.0.0 --port 8000
# open http://127.0.0.1:8000/docs
```

## 3. Docker

```bash
docker compose up --build
# or
docker build -t hr-analytics-api:1.0.0 .
docker run -p 8000:8000 hr-analytics-api:1.0.0
```

## 4. Endpoints

| method | path             | purpose                                        |
|--------|------------------|------------------------------------------------|
| GET    | `/health`        | liveness + loaded model metrics                |
| GET    | `/schema`        | allowed values for every categorical field    |
| POST   | `/predict`       | single-record prediction                       |
| POST   | `/predict_batch` | batch prediction (JSON list under `items`)     |
| GET    | `/docs`          | Swagger UI (auto)                              |

### Sample request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" -d '{
    "city_development_index": 0.92,
    "gender": "Male",
    "relevent_experience": "Has relevent experience",
    "enrolled_university": "no_enrollment",
    "education_level": "Graduate",
    "major_discipline": "STEM",
    "experience": ">20",
    "company_size": null,
    "company_type": null,
    "last_new_job": "1",
    "training_hours": 36
  }'
```

### Sample response

```json
{
  "prediction": 1,
  "label": "looking_for_job_change",
  "probability_looking_for_job_change": 0.71,
  "probability_stay": 0.29,
  "threshold": 0.5
}
```

## 5. Prediction threshold

Default `0.5`. Override at container/process start:

```bash
PREDICTION_THRESHOLD=0.35 uvicorn app.main:app --port 8000
```

## 6. Missing / unknown values

- Any field may be `null` — imputed the same way as in training.
- Unknown ordinal categories → encoded as `-1` (as in the notebook).
- Unknown one-hot categories → all-zero one-hot row (`handle_unknown='ignore'`).
