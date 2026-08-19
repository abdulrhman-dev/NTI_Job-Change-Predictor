"""FastAPI service for the HR-analytics job-change classifier.

Endpoints
---------
GET  /              → static single-page frontend (frontend/index.html)
GET  /docs          → Swagger UI (auto)
GET  /health        → liveness + model metadata
GET  /schema        → allowed values for each categorical field
POST /predict       → single-record prediction
POST /predict_batch → batch prediction
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .models import (BatchRequest, BatchResponse, EnrolleeFeatures,
                     HealthResponse, PredictionResponse, SchemaResponse)
from .preprocessing import transform_preprocessing
from .schema import (COMPANY_SIZE_MAP, LAST_NEW_JOB_MAP, ONEHOT_CATEGORIES,
                     ORDINAL_CATEGORIES, RAW_INPUT_COLUMNS)

logger = logging.getLogger("hr-api")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s | %(message)s")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    str(BASE_DIR / "artifacts" / "model_bundle.joblib"),
)
FRONTEND_DIR = BASE_DIR / "frontend"
THRESHOLD = float(os.environ.get("PREDICTION_THRESHOLD", "0.5"))

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from xgboost import XGBClassifier  # local import keeps startup errors clear

    logger.info(f"loading model bundle from {MODEL_PATH}")
    bundle_path = Path(MODEL_PATH)
    if not bundle_path.exists():
        raise RuntimeError(
            f"model bundle not found at {MODEL_PATH}. Run `python train.py` first."
        )

    sidecar = joblib.load(bundle_path)

    # Backward-compat: original v1 bundles stored the fitted XGBClassifier
    # directly. Those are the ones that break across XGBoost versions.
    if "model" in sidecar and "booster_filename" not in sidecar:
        raise RuntimeError(
            "Legacy model bundle detected (pickled XGBClassifier). "
            "This format is not version-portable. Re-run `python train.py` "
            "to produce the new .ubj-based bundle."
        )

    booster_path = bundle_path.parent / sidecar["booster_filename"]
    if not booster_path.exists():
        raise RuntimeError(f"booster file not found at {booster_path}")

    init_params = dict(sidecar["xgb_init_params"])
    model = XGBClassifier(**init_params)
    model.load_model(str(booster_path))

    STATE["model"] = model
    STATE["preprocessor"] = sidecar["preprocessor"]
    STATE["metrics"] = sidecar["metrics"]
    STATE["columns"] = sidecar["sklearn_columns"]
    logger.info(f"model loaded — {len(STATE['columns'])} features, "
                f"CV ROC-AUC={STATE['metrics']['cv_best_roc_auc']:.4f}")
    yield
    STATE.clear()


app = FastAPI(
    title="HR Analytics — Job Change Predictor",
    description=(
        "Predicts whether a data-science trainee is looking for a job change "
        "(target=1) or will stay (target=0)."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

# Same-origin frontend → CORS is not required, but we keep a permissive
# policy so the API also works when called from other tools.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ---------- Frontend (static SPA) ----------
if FRONTEND_DIR.is_dir():
    # Serve any css/js/asset files that live alongside index.html.
    app.mount(
        "/static",
        StaticFiles(directory=str(FRONTEND_DIR)),
        name="static",
    )

    @app.get("/", include_in_schema=False)
    def _index():
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def _favicon():
        fav = FRONTEND_DIR / "favicon.ico"
        if fav.exists():
            return FileResponse(fav)
        raise HTTPException(status_code=404)
else:
    logger.warning(f"frontend directory not found at {FRONTEND_DIR}; "
                   "the root path will 404.")


# ---------- API endpoints ----------
@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(
        status="ok",
        model_loaded="model" in STATE,
        n_features=len(STATE.get("columns", [])),
        model_metrics=STATE.get("metrics", {}),
    )


@app.get("/schema", response_model=SchemaResponse, tags=["meta"])
def get_schema():
    return SchemaResponse(
        ordinal_categories=ORDINAL_CATEGORIES,
        onehot_categories=ONEHOT_CATEGORIES,
        company_size_options=list(COMPANY_SIZE_MAP.keys()),
        last_new_job_options=list(LAST_NEW_JOB_MAP.keys()),
        experience_hint="'<1', '1'..'20', or '>20'",
        raw_input_columns=RAW_INPUT_COLUMNS,
    )


def _predict_frame(df_raw: pd.DataFrame) -> list[PredictionResponse]:
    if "model" not in STATE:
        raise HTTPException(503, "Model not loaded yet.")
    try:
        X = transform_preprocessing(df_raw, STATE["preprocessor"])
        probas = STATE["model"].predict_proba(X)[:, 1]
    except Exception as e:  # noqa: BLE001
        logger.exception("preprocessing/inference error")
        raise HTTPException(400, f"Failed to process input: {e}") from e

    out = []
    for p in probas:
        pred = int(p >= THRESHOLD)
        out.append(PredictionResponse(
            prediction=pred,
            label="looking_for_job_change" if pred == 1 else "stay",
            probability_looking_for_job_change=float(p),
            probability_stay=float(1.0 - p),
            threshold=THRESHOLD,
        ))
    return out


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(features: EnrolleeFeatures):
    df = pd.DataFrame([features.model_dump()])
    return _predict_frame(df)[0]


@app.post("/predict_batch", response_model=BatchResponse, tags=["inference"])
def predict_batch(req: BatchRequest):
    if not req.items:
        raise HTTPException(400, "items must be a non-empty list")
    df = pd.DataFrame([it.model_dump() for it in req.items])
    preds = _predict_frame(df)
    return BatchResponse(predictions=preds, count=len(preds))
