from fastapi.testclient import TestClient

from app.main import app
from app.sentiment import predictor as sentiment_predictor


def test_sentiment_positive():
    with TestClient(app) as client:
        resp = client.post(
            "/v1/sentiment/analyze",
            json={
                "teks_catatan": "belajar perkalian dan pembagian pecahan ya - udah lancar. fokus bagus"
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sentiment"] == "positif"
    assert 0.0 <= data["confidence"] <= 1.0


def test_sentiment_negative():
    with TestClient(app) as client:
        resp = client.post(
            "/v1/sentiment/analyze",
            json={
                "teks_catatan": "materi bilangan sampai 20, blm paham dan materi diulang karena masih bingung"
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sentiment"] == "negatif"
    assert 0.0 <= data["confidence"] <= 1.0


def test_sentiment_batch():
    with TestClient(app) as client:
        resp = client.post(
            "/v1/sentiment/analyze-batch",
            json={
                "items": [
                    {"teks_catatan": "bacaan tajwid sudah lancar dan paham"},
                    {"teks_catatan": "masih susah mengeja dan sulit fokus"},
                ]
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert data["positif_count"] == 1
    assert data["negatif_count"] == 1


def test_sentiment_rejects_invalid_and_extra_fields_422():
    with TestClient(app) as client:
        r_space = client.post("/v1/sentiment/analyze", json={"teks_catatan": "   "})
        r_symbols = client.post("/v1/sentiment/analyze", json={"teks_catatan": "---"})
        r_extra = client.post(
            "/v1/sentiment/analyze",
            json={"teks_catatan": "bacaan lancar", "nama_murid": "Budi"},
        )
        r_empty_batch = client.post("/v1/sentiment/analyze-batch", json={"items": []})

    assert r_space.status_code == 422
    assert r_symbols.status_code == 422
    assert r_extra.status_code == 422
    assert r_empty_batch.status_code == 422


def test_sentiment_returns_safe_503_when_model_missing(monkeypatch):
    def _raise_missing():
        raise FileNotFoundError("/internal/secret/sentiment_model.pkl")

    monkeypatch.setattr(sentiment_predictor, "get_sentiment_model", _raise_missing)
    with TestClient(app) as client:
        r_single = client.post(
            "/v1/sentiment/analyze",
            json={"teks_catatan": "belajar matematika sudah lancar"},
        )
        r_batch = client.post(
            "/v1/sentiment/analyze-batch",
            json={"items": [{"teks_catatan": "belajar matematika sudah lancar"}]},
        )

    assert r_single.status_code == 503
    assert r_batch.status_code == 503
    assert "/internal/secret" not in r_single.json()["detail"]
    assert "/internal/secret" not in r_batch.json()["detail"]


def test_health_and_root_report_sentiment_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/health")
        r_root = client.get("/")

    assert r_health.status_code == 200
    assert r_health.json()["sentiment_ready"] is True
    assert r_root.status_code == 200
    assert r_root.json()["sentiment_endpoint"] == "/v1/sentiment/analyze"
    assert r_root.json()["sentiment_batch_endpoint"] == "/v1/sentiment/analyze-batch"
