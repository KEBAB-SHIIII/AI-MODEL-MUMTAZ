"""
Konfigurasi Environment & Konstanta Resmi untuk Modul Asisten Bimbel Mumtaz.

Memuat `.env` di root proyek (jika ada) tanpa menimpa environment variable OS / Docker
yang sudah di-set lebih dulu (`override=False`).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = BASE_DIR / ".env"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
KNOWLEDGE_BASE_PATH = Path(__file__).resolve().parent / "knowledge_base.json"
RAG_INDEX_PATH = ARTIFACTS_DIR / "rag_index.faiss"
RAG_CHUNKS_PATH = ARTIFACTS_DIR / "rag_chunks.json"
INTENT_MODEL_PATH = ARTIFACTS_DIR / "intent_model.pkl"
INTENT_METADATA_PATH = ARTIFACTS_DIR / "intent_metadata.json"

# Konstanta tautan & kontak resmi Bimbel Mumtaz Sampit
WHATSAPP_NUMBER_DISPLAY = "+62 877-4248-6612"
WHATSAPP_BASE_URL = "https://wa.me/6287742486612"
REGISTRATION_FORM_URL = "https://www.mumtazbimbel.web.id/#kontak"
PARENT_PORTAL_URL = "https://app.mumtazbimbel.web.id/login/orang-tua"

DEFAULT_CORS_ORIGINS = (
    "https://www.mumtazbimbel.web.id",
    "https://mumtazbimbel.web.id",
    "https://app.mumtazbimbel.web.id",
    "http://localhost:5173",
    "http://localhost:3000",
)

load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)


def _parse_float_env(
    name: str, default: float, min_value: float, max_value: float
) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


def _parse_int_env(name: str, default: int, min_value: int, max_value: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


def _parse_csv_env(raw: str | None, exclude: set[str] | None = None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ()
    result: list[str] = []
    seen = {item.lower() for item in (exclude or set())}
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return tuple(result)


@dataclass(frozen=True)
class AssistantSettings:
    provider: str
    gemini_api_key: str
    embedding_model: str
    embedding_dim: int
    generation_model: str
    fallback_models: tuple[str, ...]
    timeout_seconds: float
    temperature: float
    max_output_tokens: int
    thinking_level: str | None
    rag_top_k: int
    rag_min_similarity: float
    intent_min_confidence: float

    @property
    def is_configured(self) -> bool:
        if self.provider == "gemini":
            return bool(self.gemini_api_key)
        return False

    @property
    def candidate_models(self) -> tuple[str, ...]:
        return (self.generation_model, *self.fallback_models)


def get_assistant_settings() -> AssistantSettings:
    """Membaca konfigurasi terbaru asisten dari environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    embedding_model = (
        os.getenv("ASSISTANT_EMBEDDING_MODEL", "gemini-embedding-001").strip()
        or "gemini-embedding-001"
    )
    embedding_dim = _parse_int_env(
        "ASSISTANT_EMBEDDING_DIM", default=768, min_value=256, max_value=3072
    )
    generation_model = (
        os.getenv("ASSISTANT_GENERATION_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite"
    )
    fallback_models = _parse_csv_env(
        os.getenv(
            "ASSISTANT_FALLBACK_MODELS", "gemini-3.6-flash,gemini-3.5-flash"
        ),
        exclude={generation_model},
    )
    timeout_seconds = _parse_float_env(
        "ASSISTANT_TIMEOUT_SECONDS", default=20.0, min_value=1.0, max_value=29.0
    )
    temperature = _parse_float_env(
        "ASSISTANT_TEMPERATURE", default=0.2, min_value=0.0, max_value=1.0
    )
    max_output_tokens = _parse_int_env(
        "ASSISTANT_MAX_OUTPUT_TOKENS", default=512, min_value=128, max_value=1024
    )
    raw_thinking = (
        os.getenv("ASSISTANT_THINKING_LEVEL", "MINIMAL").strip().upper()
    )
    thinking_level = None if raw_thinking in ("", "NONE", "DEFAULT") else raw_thinking
    rag_top_k = _parse_int_env(
        "ASSISTANT_RAG_TOP_K", default=4, min_value=1, max_value=6
    )
    rag_min_similarity = _parse_float_env(
        "ASSISTANT_RAG_MIN_SIMILARITY", default=0.52, min_value=0.0, max_value=1.0
    )
    intent_min_confidence = _parse_float_env(
        "ASSISTANT_INTENT_MIN_CONFIDENCE", default=0.60, min_value=0.0, max_value=1.0
    )

    return AssistantSettings(
        provider=provider,
        gemini_api_key=gemini_api_key,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        generation_model=generation_model,
        fallback_models=fallback_models,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        rag_top_k=rag_top_k,
        rag_min_similarity=rag_min_similarity,
        intent_min_confidence=intent_min_confidence,
    )


def get_cors_allow_origins() -> list[str]:
    """Mengambil daftar origin CORS yang diizinkan untuk akses browser/Landing Page."""
    raw = os.getenv("CORS_ALLOW_ORIGINS")
    parsed = _parse_csv_env(raw)
    if parsed:
        return list(parsed)
    return list(DEFAULT_CORS_ORIGINS)
