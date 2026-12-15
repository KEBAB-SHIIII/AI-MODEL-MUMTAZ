from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SentimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    teks_catatan: str = Field(
        ...,
        min_length=2,
        max_length=3000,
        description="Teks catatan pertemuan atau ulasan pembelajaran",
    )

    @field_validator("teks_catatan")
    @classmethod
    def validate_meaningful_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2 or not any(ch.isalnum() for ch in cleaned):
            raise ValueError(
                "teks_catatan minimal 2 karakter bermakna (bukan spasi atau simbol saja)"
            )
        return cleaned


class SentimentResponse(BaseModel):
    sentiment: Literal["positif", "negatif"]
    label_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_used: str = "calibrated-linear-svm-tfidf"


class SentimentBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[SentimentRequest] = Field(..., min_length=1, max_length=100)


class SentimentBatchResponse(BaseModel):
    total: int
    positif_count: int
    negatif_count: int
    results: list[SentimentResponse]
