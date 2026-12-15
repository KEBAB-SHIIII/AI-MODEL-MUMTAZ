from fastapi import APIRouter, HTTPException
from app.sentiment.predictor import predict_sentiment
from app.sentiment.schemas import (
    SentimentBatchRequest,
    SentimentBatchResponse,
    SentimentRequest,
    SentimentResponse,
)

router = APIRouter(prefix="/v1/sentiment", tags=["Sentiment Classification"])


@router.post("/analyze", response_model=SentimentResponse)
def analyze_sentiment(payload: SentimentRequest) -> SentimentResponse:
    try:
        result = predict_sentiment(payload.teks_catatan)
        return SentimentResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/analyze-batch", response_model=SentimentBatchResponse)
def analyze_sentiment_batch(payload: SentimentBatchRequest) -> SentimentBatchResponse:
    try:
        results = [SentimentResponse(**predict_sentiment(item.teks_catatan)) for item in payload.items]
        positif_count = sum(1 for r in results if r.sentiment == "positif")
        negatif_count = len(results) - positif_count
        return SentimentBatchResponse(
            total=len(results),
            positif_count=positif_count,
            negatif_count=negatif_count,
            results=results,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
