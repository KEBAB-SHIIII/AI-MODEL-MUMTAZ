from typing import Literal
from pydantic import BaseModel, Field


class SentimentRequest(BaseModel):
    teks_catatan: str = Field(
        ...,
        min_length=2,
        max_length=3000,
        description="Teks catatan pertemuan atau ulasan pembelajaran",
    )


class SentimentResponse(BaseModel):
    sentiment: Literal["positif", "negatif"]
    label_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_used: str = "calibrated-linear-svm-tfidf"


class SentimentBatchRequest(BaseModel):
    items: list[SentimentRequest] = Field(..., min_length=1, max_length=100)


class SentimentBatchResponse(BaseModel):
    total: int
    positif_count: int
    negatif_count: int
    results: list[SentimentResponse]
