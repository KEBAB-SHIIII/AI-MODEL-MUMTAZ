"""
Adapter RAG (Retrieval + Gemini Generation + Sanitasi 3 Zona & CTA Resmi).

Mengisolasi panggilan jaringan eksternal, timeout, retry singkat + fallback model otomatis,
dan sanitasi deterministik agar jawaban selalu bebas halusinasi dan aman.
"""

import asyncio
import json
import logging
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from .config import (
    PARENT_PORTAL_URL,
    REGISTRATION_FORM_URL,
    WHATSAPP_BASE_URL,
    AssistantSettings,
    get_assistant_settings,
)
from .prompt_builder import OUT_OF_SCOPE_DEFAULT_ANSWER, build_rag_prompts
from .retriever import FaissRetriever
from .schemas import (
    AssistantLLMOutput,
    AssistantResponse,
    IntentType,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_PER_MODEL_RETRY_DELAYS = (0.5,)
_WHATSAPP_MENTION_PATTERNS = (
    "whatsapp",
    "wa.me/",
    "877-4248-6612",
    "6287742486612",
    "087742486612",
    "hubungi admin",
    "menghubungi admin",
    "konfirmasi ke admin",
    "konfirmasi langsung",
    "konfirmasikan langsung",
)
_PORTAL_URL_PATTERNS = (
    "app.mumtazbimbel.web.id",
    "/login/orang-tua",
)
_REGISTRATION_MENTION_PATTERNS = (
    "mumtazbimbel.web.id/#kontak",
    "#kontak",
    "formulir pendaftaran",
)


class AssistantNotConfiguredError(RuntimeError):
    """Dilempar bila GEMINI_API_KEY / provider asisten belum dikonfigurasi."""


class AssistantTimeoutError(RuntimeError):
    """Dilempar bila proses embedding atau generation melebihi batas waktu."""


class AssistantProviderError(RuntimeError):
    """Dilempar bila komunikasi ke model eksternal gagal atau respons tidak valid."""


def build_whatsapp_url(prefill_message: str) -> str:
    return f"{WHATSAPP_BASE_URL}?text={quote(prefill_message)}"


def _extract_json_dict(response: Any) -> dict[str, Any]:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        return parsed.model_dump()
    if isinstance(parsed, dict):
        return parsed

    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise AssistantProviderError("Respons LLM kosong")

    cleaned_text = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise AssistantProviderError("Respons LLM tidak berupa JSON valid") from exc

    if not isinstance(data, dict):
        raise AssistantProviderError("Respons JSON LLM bukan objek")
    return data


def _parse_thinking_level(raw_level: str | None) -> types.ThinkingLevel | None:
    if not raw_level:
        return None
    normalized = raw_level.strip().upper()
    return types.ThinkingLevel.__members__.get(normalized)


def _build_gemini_config(
    settings: AssistantSettings, system_prompt: str
) -> types.GenerateContentConfig:
    thinking_level = _parse_thinking_level(settings.thinking_level)
    thinking_config = (
        types.ThinkingConfig(thinking_level=thinking_level)
        if thinking_level is not None
        else None
    )
    return types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=settings.temperature,
        max_output_tokens=settings.max_output_tokens,
        response_mime_type="application/json",
        response_schema=AssistantLLMOutput,
        thinking_config=thinking_config,
    )


def _is_retryable_status(status_code: Any) -> bool:
    try:
        return int(status_code) >= 500
    except (TypeError, ValueError):
        return False


def _is_fallback_eligible_client_error(status_code: Any) -> bool:
    return status_code in (404, 429)


async def _generate_with_retry_and_fallback(
    client: genai.Client,
    models: Sequence[str],
    user_prompt: str,
    gen_config: types.GenerateContentConfig,
) -> tuple[Any, str]:
    max_attempts = 1 + len(_PER_MODEL_RETRY_DELAYS)
    last_error: Exception | None = None

    async with client.aio as async_client:
        for model_index, model_name in enumerate(models):
            has_next_model = model_index < len(models) - 1
            for attempt in range(1, max_attempts + 1):
                try:
                    response = await async_client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=gen_config,
                    )
                    return response, model_name
                except genai_errors.APIError as exc:
                    last_error = exc
                    status_code = getattr(exc, "code", None)
                    if _is_retryable_status(status_code):
                        if attempt < max_attempts:
                            await asyncio.sleep(_PER_MODEL_RETRY_DELAYS[attempt - 1])
                            continue
                        if has_next_model:
                            logger.warning(
                                "Model RAG %s error (%s); fallback ke model cadangan.",
                                model_name,
                                status_code,
                            )
                            break
                    elif _is_fallback_eligible_client_error(status_code) and has_next_model:
                        logger.warning(
                            "Model RAG %s tidak tersedia/limit (%s); fallback.",
                            model_name,
                            status_code,
                        )
                        break
                    raise AssistantProviderError(
                        f"Layanan LLM menolak permintaan (status={status_code})"
                    ) from exc
                except Exception as exc:
                    last_error = exc
                    if attempt < max_attempts:
                        await asyncio.sleep(_PER_MODEL_RETRY_DELAYS[attempt - 1])
                        continue
                    if has_next_model:
                        break
                    raise AssistantProviderError(
                        "Gagal berkomunikasi dengan layanan LLM"
                    ) from exc

    raise AssistantProviderError("Semua kandidat model LLM gagal merespons") from last_error


def _resolve_cta(
    status: str,
    used_ids: list[str],
    intent: IntentType | None,
    question: str,
    answer: str = "",
) -> tuple[str | None, str | None]:
    """Menentukan tombol aksi (CTA) secara deterministik berdasarkan zona, chunk, intent, dan isi jawaban."""
    if status == "out_of_scope":
        return None, None

    if status == "needs_admin":
        wa_text = (
            "Halo Admin Bimbel Mumtaz Sampit, saya ingin mengonfirmasi pertanyaan berikut: "
            f"{question[:160]}"
        )
        return "Konfirmasi ke Admin via WhatsApp", build_whatsapp_url(wa_text)

    used_set = set(used_ids)
    answer_lower = answer.lower()

    if (
        "portal_orang_tua" in used_set
        or intent == "portal_orang_tua"
        or any(pattern in answer_lower for pattern in _PORTAL_URL_PATTERNS)
    ):
        return "Buka Portal Orang Tua", PARENT_PORTAL_URL

    if "kendala_dan_ganti_tutor" in used_set:
        wa_text = (
            "Halo Admin Bimbel Mumtaz Sampit, saya ingin berkonsultasi terkait kendala sesi/tutor."
        )
        return "Hubungi Admin via WhatsApp", build_whatsapp_url(wa_text)

    if "alamat_kontak_medsos" in used_set:
        wa_text = (
            "Halo Admin Bimbel Mumtaz Sampit, saya ingin bertanya terkait: "
            f"{question[:160]}"
        )
        return "Hubungi Admin via WhatsApp", build_whatsapp_url(wa_text)

    if "cara_pendaftaran" in used_set or any(
        pattern in answer_lower for pattern in _REGISTRATION_MENTION_PATTERNS
    ):
        return "Daftar Les Privat Online", REGISTRATION_FORM_URL

    if "aturan_kehadiran_dan_reschedule" in used_set or any(
        pattern in answer_lower for pattern in _WHATSAPP_MENTION_PATTERNS
    ):
        wa_text = (
            "Halo Admin Bimbel Mumtaz Sampit, saya ingin bertanya terkait: "
            f"{question[:160]}"
        )
        return "Hubungi Admin via WhatsApp", build_whatsapp_url(wa_text)

    if intent == "pendaftaran_biaya" or "biaya_dan_sistem_pembayaran" in used_set:
        return "Daftar Les Privat Online", REGISTRATION_FORM_URL

    if "portal orang tua" in answer_lower:
        return "Buka Portal Orang Tua", PARENT_PORTAL_URL

    return None, None


def sanitize_rag_response(
    llm_output: AssistantLLMOutput,
    retrieved_chunks: Sequence[RetrievedChunk],
    model_used: str,
    question: str,
    intent: IntentType | None = None,
) -> AssistantResponse:
    """Menegakkan aturan 3 Zona, whitelist sumber chunk, dan CTA deterministik."""
    chunk_map = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    clean_answer = " ".join(llm_output.answer.split()).strip()
    if not clean_answer:
        clean_answer = OUT_OF_SCOPE_DEFAULT_ANSWER

    if llm_output.status == "out_of_scope":
        return AssistantResponse(
            answer=clean_answer,
            status="out_of_scope",
            intent=intent,
            route="out_of_scope",
            in_scope=False,
            sources=[],
            action_label=None,
            action_url=None,
            model_used=model_used,
        )

    # Whitelist hanya chunk_id yang benar-benar ada di hasil retrieval
    valid_used_ids: list[str] = []
    sources: list[str] = []
    for cid in llm_output.used_chunk_ids:
        if cid in chunk_map and cid not in valid_used_ids:
            valid_used_ids.append(cid)
            sources.append(chunk_map[cid].title)

    action_label, action_url = _resolve_cta(
        status=llm_output.status,
        used_ids=valid_used_ids,
        intent=intent,
        question=question,
        answer=clean_answer,
    )

    return AssistantResponse(
        answer=clean_answer,
        status=llm_output.status,
        intent=intent,
        route="rag",
        in_scope=True,
        sources=sources,
        action_label=action_label,
        action_url=action_url,
        model_used=model_used,
    )


async def answer_with_rag(
    question: str,
    retriever: FaissRetriever,
    intent: IntentType | None = None,
    settings: AssistantSettings | None = None,
) -> AssistantResponse:
    """Menjalankan pipeline RAG end-to-end: Embed query -> FAISS -> Threshold -> Gemini 3 Zona."""
    cfg = settings or get_assistant_settings()
    if not cfg.is_configured:
        raise AssistantNotConfiguredError(
            "GEMINI_API_KEY belum dikonfigurasi untuk layanan asisten."
        )

    async def _run_pipeline() -> AssistantResponse:
        chunks = await retriever.retrieve(question, top_k=cfg.rag_top_k, settings=cfg)
        if not chunks or chunks[0].score < cfg.rag_min_similarity:
            return AssistantResponse(
                answer=OUT_OF_SCOPE_DEFAULT_ANSWER,
                status="out_of_scope",
                intent=intent,
                route="out_of_scope",
                in_scope=False,
                sources=[],
                action_label=None,
                action_url=None,
                model_used="faiss-threshold-guard",
            )

        system_prompt, user_prompt = build_rag_prompts(question, chunks)
        gen_config = _build_gemini_config(cfg, system_prompt)
        client = genai.Client(api_key=cfg.gemini_api_key)
        response, model_used = await _generate_with_retry_and_fallback(
            client=client,
            models=cfg.candidate_models,
            user_prompt=user_prompt,
            gen_config=gen_config,
        )
        raw_dict = _extract_json_dict(response)
        llm_output = AssistantLLMOutput.model_validate(raw_dict)
        return sanitize_rag_response(
            llm_output=llm_output,
            retrieved_chunks=chunks,
            model_used=model_used,
            question=question,
            intent=intent,
        )

    try:
        return await asyncio.wait_for(_run_pipeline(), timeout=cfg.timeout_seconds)
    except asyncio.TimeoutError as exc:
        logger.warning("RAG asisten timeout melebihi %.1f detik", cfg.timeout_seconds)
        raise AssistantTimeoutError(
            "Layanan asisten melebihi batas waktu."
        ) from exc
    except (AssistantNotConfiguredError, AssistantTimeoutError, AssistantProviderError):
        raise
    except Exception as exc:
        logger.warning("Gagal memproses RAG asisten (type=%s)", type(exc).__name__)
        raise AssistantProviderError("Gagal memproses permintaan asisten.") from exc
