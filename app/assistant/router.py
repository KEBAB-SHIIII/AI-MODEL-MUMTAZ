"""Router FastAPI untuk Endpoint `POST /v1/assistant/ask` (Intent Router + RAG FAISS)."""

import logging

from fastapi import APIRouter, HTTPException, Request

from .intent_router import route_assistant_query
from .rag_client import (
    AssistantNotConfiguredError,
    AssistantProviderError,
    AssistantTimeoutError,
)
from .schemas import AssistantRequest, AssistantResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/assistant", tags=["Assistant RAG & Intent"])


@router.post("/ask", response_model=AssistantResponse)
async def ask_assistant(
    payload: AssistantRequest,
    request: Request,
) -> AssistantResponse:
    """
    Asisten informasi resmi Bimbel Mumtaz Sampit dengan **5-Kelas Intent Router**
    (`intent_model.pkl`) di pintu masuk dan **RAG (`FAISS` + Gemini)** 3 Zona.
    """
    retriever = getattr(request.app.state, "rag_retriever", None)
    classifier = getattr(request.app.state, "intent_classifier", None)

    try:
        return await route_assistant_query(
            message=payload.message,
            retriever=retriever,
            classifier=classifier,
        )
    except AssistantNotConfiguredError as exc:
        logger.warning(
            "Endpoint /v1/assistant/ask dipanggil namun konfigurasi/artefak belum siap."
        )
        raise HTTPException(
            status_code=503,
            detail="Layanan asisten AI belum dikonfigurasi.",
        ) from exc
    except AssistantTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Layanan asisten AI melebihi batas waktu. Silakan coba lagi atau hubungi Admin via WhatsApp.",
        ) from exc
    except AssistantProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail="Gagal memproses jawaban asisten AI. Silakan coba lagi atau hubungi Admin via WhatsApp.",
        ) from exc
