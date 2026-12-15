from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_sentiment_positive():
    resp = client.post(
        "/v1/sentiment/analyze",
        json={"teks_catatan": "belajar perkalian dan pembagian pecahan ya - udah lancar. fokus bagus"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sentiment"] == "positif"
    assert 0.0 <= data["confidence"] <= 1.0


def test_sentiment_negative():
    resp = client.post(
        "/v1/sentiment/analyze",
        json={"teks_catatan": "materi bilangan sampai 20, blm paham dan materi diulang karena masih bingung"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sentiment"] == "negatif"
    assert 0.0 <= data["confidence"] <= 1.0


def test_sentiment_batch():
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
