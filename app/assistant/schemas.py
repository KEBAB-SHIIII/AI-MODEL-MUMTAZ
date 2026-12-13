"""Skema Kontrak Pydantic untuk Modul Asisten Layanan Bimbel Mumtaz."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

AssistantStatus = Literal["answered", "needs_admin", "out_of_scope"]
AssistantRoute = Literal["rag", "portal_guide", "escalate_admin", "out_of_scope"]
IntentType = Literal[
    "tanya_layanan",
    "pendaftaran_biaya",
    "portal_orang_tua",
    "keluhan_eskalasi",
    "out_of_scope",
]


class AssistantRequest(BaseModel):
    """Payload permintaan ke endpoint `POST /v1/assistant/ask`."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        max_length=500,
        description="Pertanyaan calon wali murid atau orang tua.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Pertanyaan tidak boleh kosong.")
        return cleaned


class RetrievedChunk(BaseModel):
    """Satu chunk knowledge base beserta skor cosine similarity dari FAISS."""

    chunk_id: str
    title: str
    category: str
    content: str
    score: float


class AssistantLLMOutput(BaseModel):
    """Skema Structured Output yang dikembalikan langsung oleh Google Gemini."""

    status: AssistantStatus
    answer: str = Field(min_length=1, max_length=1200)
    used_chunk_ids: list[str] = Field(default_factory=list, max_length=6)


class AssistantResponse(BaseModel):
    """Payload respons final HTTP 200 dari `POST /v1/assistant/ask`."""

    answer: str = Field(min_length=1, max_length=1200)
    status: AssistantStatus
    intent: Optional[IntentType] = None
    route: AssistantRoute
    in_scope: bool
    sources: list[str] = Field(default_factory=list)
    action_label: Optional[str] = None
    action_url: Optional[str] = None
    model_used: str
