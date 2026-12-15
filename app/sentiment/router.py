from fastapi import APIRouter, HTTPException

from app.sentiment.predictor import predict_sentiment, predict_sentiment_batch
from app.sentiment.schemas import (
    SentimentBatchRequest,
    SentimentBatchResponse,
    SentimentRequest,
    SentimentResponse,
)

router = APIRouter(prefix="/v1/sentiment", tags=["Sentiment Classification"])

_SENTIMENT_NOT_READY_DETAIL = "Model klasifikasi sentimen belum tersedia di server."


@router.post("/analyze", response_model=SentimentResponse)
def analyze_sentiment(payload: SentimentRequest) -> SentimentResponse:
    try:
        result = predict_sentiment(payload.teks_catatan)
        return SentimentResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail=_SENTIMENT_NOT_READY_DETAIL
        ) from exc


@router.post("/analyze-batch", response_model=SentimentBatchResponse)
def analyze_sentiment_batch(payload: SentimentBatchRequest) -> SentimentBatchResponse:
    try:
        raw_results = predict_sentiment_batch(
            [item.teks_catatan for item in payload.items]
        )
        results = [SentimentResponse(**res) for res in raw_results]
        positif_count = sum(1 for r in results if r.sentiment == "positif")
        negatif_count = len(results) - positif_count
        return SentimentBatchResponse(
            total=len(results),
            positif_count=positif_count,
            negatif_count=negatif_count,
            results=results,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail=_SENTIMENT_NOT_READY_DETAIL
        ) from exc
