"""
Intent Classifier & Deterministic Router untuk Endpoint `POST /v1/assistant/ask`.

Memuat pipeline klasifikasi 5-kelas (`artifacts/intent_model.pkl`) di pintu depan untuk:
- `keluhan_eskalasi` -> Eskalasi langsung ke WhatsApp Admin / Pemilik (0 token LLM)
- `portal_orang_tua` -> Panduan langsung + tautan Portal Orang Tua (0 token LLM)
- `out_of_scope`     -> Penolakan sopan langsung (0 token LLM)
- `tanya_layanan` / `pendaftaran_biaya` / confidence rendah -> Delegasi ke RAG FAISS + Gemini
"""

from pathlib import Path
from typing import Any, cast

import joblib

from .config import (
    INTENT_MODEL_PATH,
    PARENT_PORTAL_URL,
    WHATSAPP_NUMBER_DISPLAY,
    AssistantSettings,
    get_assistant_settings,
)
from .prompt_builder import OUT_OF_SCOPE_DEFAULT_ANSWER
from .rag_client import (
    AssistantNotConfiguredError,
    answer_with_rag,
    build_whatsapp_url,
)
from .retriever import FaissRetriever
from .schemas import AssistantResponse, IntentType

_VALID_INTENTS: set[str] = {
    "tanya_layanan",
    "pendaftaran_biaya",
    "portal_orang_tua",
    "keluhan_eskalasi",
    "out_of_scope",
}


class IntentClassifier:
    """Membungkus pipeline scikit-learn `TF-IDF + Calibrated Linear SVM`."""

    def __init__(self, pipeline: Any) -> None:
        if not hasattr(pipeline, "predict_proba") or not hasattr(pipeline, "classes_"):
            raise RuntimeError(
                "Pipeline model intent tidak valid (harus mendukung predict_proba dan classes_)."
            )
        classes = {str(c) for c in pipeline.classes_}
        if classes != _VALID_INTENTS:
            raise RuntimeError(
                f"Daftar kelas pada model intent tidak sesuai: {sorted(classes)}"
            )
        self._pipeline = pipeline

    @classmethod
    def load(cls, model_path: Path = INTENT_MODEL_PATH) -> "IntentClassifier":
        if not model_path.exists():
            raise RuntimeError(f"File model intent tidak ditemukan di: {model_path}")
        pipeline = joblib.load(model_path)
        return cls(pipeline)

    def predict(self, text: str) -> tuple[IntentType, float]:
        """Memprediksi kelas intent beserta skor confidence probabilitas tertinggi."""
        probs = self._pipeline.predict_proba([text])[0]
        best_idx = int(max(range(len(probs)), key=lambda idx: float(probs[idx])))
        predicted_label = str(self._pipeline.classes_[best_idx])
        if predicted_label not in _VALID_INTENTS:
            raise RuntimeError(f"Label intent tidak dikenal: {predicted_label}")
        return cast(IntentType, predicted_label), float(probs[best_idx])


def _build_escalation_response(message: str) -> AssistantResponse:
    prefill = (
        "Halo Admin/Pemilik Bimbel Mumtaz Sampit, saya ingin menyampaikan keluhan atau "
        f"permintaan tindak lanjut berikut: {message[:180]}"
    )
    return AssistantResponse(
        answer=(
            "Mohon maaf atas ketidaknyamanan yang Ayah/Bunda alami. Agar keluhan terkait tutor, "
            "jadwal, atau pencatatan kehadiran segera ditindaklanjuti langsung oleh Pengelola/Admin "
            f"Bimbel Mumtaz Sampit, silakan hubungi WhatsApp resmi kami di {WHATSAPP_NUMBER_DISPLAY}."
        ),
        status="answered",
        intent="keluhan_eskalasi",
        route="escalate_admin",
        in_scope=True,
        sources=[],
        action_label="Hubungi Admin via WhatsApp",
        action_url=build_whatsapp_url(prefill),
        model_used="local-intent-router",
    )


def _build_portal_guide_response() -> AssistantResponse:
    return AssistantResponse(
        answer=(
            f"Ayah/Bunda dapat memantau riwayat pertemuan serta ringkasan perkembangan belajar anak "
            f"melalui Portal Orang Tua di {PARENT_PORTAL_URL}. Cukup masuk menggunakan ID Orang Tua; "
            "satu ID Orang Tua juga dapat digunakan untuk memantau lebih dari satu anak. Jika ID "
            f"hilang atau belum diterima, silakan hubungi Admin melalui WhatsApp di {WHATSAPP_NUMBER_DISPLAY}."
        ),
        status="answered",
        intent="portal_orang_tua",
        route="portal_guide",
        in_scope=True,
        sources=["Panduan Portal Orang Tua & Ringkasan Belajar"],
        action_label="Buka Portal Orang Tua",
        action_url=PARENT_PORTAL_URL,
        model_used="local-intent-router",
    )


def _build_out_of_scope_response() -> AssistantResponse:
    return AssistantResponse(
        answer=OUT_OF_SCOPE_DEFAULT_ANSWER,
        status="out_of_scope",
        intent="out_of_scope",
        route="out_of_scope",
        in_scope=False,
        sources=[],
        action_label=None,
        action_url=None,
        model_used="local-intent-router",
    )


async def route_assistant_query(
    message: str,
    retriever: FaissRetriever | None,
    classifier: IntentClassifier | None = None,
    settings: AssistantSettings | None = None,
) -> AssistantResponse:
    """
    Mengarahkan pertanyaan ke jalur deterministik (0 token LLM) atau pipa RAG FAISS + Gemini
    berdasarkan prediksi intent dan confidence threshold.
    """
    cfg = settings or get_assistant_settings()
    selected_intent: IntentType | None = None

    if classifier is not None:
        predicted_intent, confidence = classifier.predict(message)
        if confidence >= cfg.intent_min_confidence:
            if predicted_intent == "keluhan_eskalasi":
                return _build_escalation_response(message)
            if predicted_intent == "portal_orang_tua":
                return _build_portal_guide_response()
            if predicted_intent == "out_of_scope":
                return _build_out_of_scope_response()
            selected_intent = predicted_intent

    if retriever is None:
        raise AssistantNotConfiguredError(
            "Vector database asisten (FAISS) belum siap di memori."
        )

    return await answer_with_rag(
        question=message,
        retriever=retriever,
        intent=selected_intent,
        settings=cfg,
    )
