"""
Entrypoint Utama Layanan FastAPI Mumtaz Bimbel:
1. `POST /v1/anomaly/analyze`          : Deteksi Anomali Absen Tutor (LightGBM + Guardrail).
2. `POST /v1/learning-summary/summarize`: Ringkasan Belajar Orang Tua (Generative AI Gemini).

Alur eksekusi endpoint anomaly `POST /v1/anomaly/analyze`:
1. Tahap 1 (schemas.py)           : Validasi JSON request dari Backend (`HttpAnomalyDetector`).
2. Tahap 2 (feature_extractor.py) : Ubah JSON (target, comparisons, config) -> 19 fitur angka.
3. Tahap 3 (anomaly_model.pkl)    : Prediksi status awal menggunakan model LightGBM.
4. Tahap 4 (guardrail.py)         : Guardrail deterministik untuk akurasi 100% di titik batas.
5. Tahap 5 (response_builder.py)  : Susun response JSON `{ validity, validity_reason, findings }`.
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .assistant.config import get_assistant_settings, get_cors_allow_origins
from .assistant.intent_router import IntentClassifier
from .assistant.retriever import FaissRetriever
from .assistant.router import router as assistant_router
from .feature_extractor import FEATURE_NAMES, extract_features_and_meta
from .guardrail import apply_business_guardrail
from .learning_summary.config import get_learning_summary_settings
from .learning_summary.router import router as learning_summary_router
from .response_builder import build_analyze_response
from .schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse
from .sentiment.predictor import get_sentiment_model, is_sentiment_model_ready
from .sentiment.router import router as sentiment_router
from .telegram import get_telegram_settings, notify_anomaly_if_needed

# Lokasi folder artefak model ML (relatif terhadap root proyek C:\AI-MODEL-MUMTAZ)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "anomaly_model.pkl"
METADATA_PATH = BASE_DIR / "artifacts" / "feature_metadata.json"

# Penyimpanan model di memori agar hanya di-load 1 kali saat server menyala
ml_state: dict[str, Any] = {
    "model": None,
    "metadata": None,
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Lifecycle handler FastAPI:
    Memuat `anomaly_model.pkl` dan `feature_metadata.json` ke RAM satu kali saat startup,
    lalu membersihkannya saat server dimatikan.
    """
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"File model ML tidak ditemukan di: {MODEL_PATH}. "
            "Pastikan anomaly_model.pkl sudah disalin ke folder artifacts/."
        )

    ml_state["model"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        ml_state["metadata"] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    try:
        _app.state.rag_retriever = FaissRetriever.load()
    except RuntimeError:
        _app.state.rag_retriever = None

    try:
        _app.state.intent_classifier = IntentClassifier.load()
    except RuntimeError:
        _app.state.intent_classifier = None

    try:
        get_sentiment_model()
    except FileNotFoundError:
        pass

    yield
    ml_state.clear()
    _app.state.rag_retriever = None
    _app.state.intent_classifier = None
    get_sentiment_model.cache_clear()


app = FastAPI(
    title="Mumtaz Bimbel - AI Service (Anomaly Detection, Learning Summary & Assistant)",
    description=(
        "Layanan AI FastAPI Mumtaz Bimbel: deteksi anomali absensi tutor (LightGBM + Guardrail), "
        "ringkasan perkembangan belajar orang tua (Gemini), serta asisten layanan berbasis "
        "Intent Classifier dan RAG (FAISS + Gemini)."
    ),
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_allow_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(learning_summary_router)
app.include_router(assistant_router)
app.include_router(sentiment_router)


@app.get("/", tags=["Info"])
def root():
    """Endpoint informasi dasar layanan & link dokumentasi Swagger."""
    return {
        "service": "Mumtaz Bimbel AI Service",
        "health_endpoint": "/health",
        "analyze_endpoint": "/v1/anomaly/analyze",
        "learning_summary_endpoint": "/v1/learning-summary/summarize",
        "assistant_endpoint": "/v1/assistant/ask",
        "sentiment_endpoint": "/v1/sentiment/analyze",
        "sentiment_batch_endpoint": "/v1/sentiment/analyze-batch",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """
    Endpoint untuk memastikan server FastAPI hidup dan model ML sudah termuat di memori.
    Tidak memanggil API LLM eksternal agar healthcheck selalu cepat dan gratis.
    """
    model_loaded = ml_state.get("model") is not None
    metadata = ml_state.get("metadata") or {}
    summary_settings = get_learning_summary_settings()
    assistant_settings = get_assistant_settings()
    telegram_settings = get_telegram_settings()
    assistant_ready = (
        getattr(app.state, "rag_retriever", None) is not None
        and getattr(app.state, "intent_classifier", None) is not None
        and assistant_settings.is_configured
    )
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_name=str(metadata.get("model_name", "LightGBM")),
        feature_count=len(FEATURE_NAMES),
        learning_summary_configured=summary_settings.is_configured,
        assistant_ready=assistant_ready,
        sentiment_ready=is_sentiment_model_ready(),
        telegram_alerts_configured=telegram_settings.is_configured,
    )


@app.post(
    "/v1/anomaly/analyze", response_model=AnalyzeResponse, tags=["Anomaly Detection"]
)
def analyze_anomaly(
    payload: AnalyzeRequest,
    background_tasks: BackgroundTasks,
) -> AnalyzeResponse:
    """
    Endpoint utama yang dipanggil oleh `HttpAnomalyDetector` di Backend Node.js
    setiap kali tutor mengirim (submit) atau merevisi absensi sesi les.
    """
    model = ml_state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model ML belum siap di memori.")

    # Tahap 2: Ekstraksi 19 fitur numerik + helper_meta dari JSON Backend
    features, helper_meta = extract_features_and_meta(
        target=payload.target,
        comparisons=payload.comparisons,
        config=payload.config,
    )

    # Tahap 3: Susun DataFrame 1 baris sesuai urutan baku FEATURE_NAMES lalu prediksi dg LightGBM
    row_df = pd.DataFrame(
        [[features[col] for col in FEATURE_NAMES]], columns=FEATURE_NAMES
    )
    raw_prediction = str(model.predict(row_df)[0])

    # Tahap 4: Terapkan Guardrail deterministik untuk memastikan akurasi 100% di garis batas
    final_validity = apply_business_guardrail(raw_prediction, features)

    # Tahap 5: Bangun response JSON (validity, validity_reason, findings Bahasa Indonesia)
    result = build_analyze_response(
        target=payload.target,
        config=payload.config,
        features=features,
        helper_meta=helper_meta,
        final_validity=final_validity,
    )

    # Tahap 6 (Opsional & Non-blocking): Kirim push alert ke Telegram bila sesi bermasalah
    if result.validity in ("needs_revision", "rejected"):
        background_tasks.add_task(notify_anomaly_if_needed, payload.target, result)

    return result
