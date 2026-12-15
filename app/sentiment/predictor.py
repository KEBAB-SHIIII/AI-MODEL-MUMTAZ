import re
from functools import lru_cache
from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "sentiment_model.pkl"


def preprocess_text(text: str) -> str:
    t = str(text).lower()
    replacements = {
        r"\bblm\b": "belum", r"\btdk\b": "tidak", r"\bmsh\b": "masih", r"\bmaish\b": "masih",
        r"\bussah\b": "susah", r"\bperul\b": "perlu", r"\bdiulg\b": "diulang", r"\biudlg\b": "diulang",
        r"\bkdl\b": "kendala", r"\bkdg\b": "kadang", r"\bdgn\b": "dengan", r"\bfks\b": "fokus",
        r"\bmtr\b": "materi", r"\bmtarei\b": "materi", r"\bnlcr\b": "lancar", r"\bsbeagian\b": "sebagian",
        r"\bpham\b": "paham", r"\bmuali\b": "mulai", r"\bsrg\b": "sering", r"\bslh\b": "salah",
        r"\bbasgu\b": "bagus", r"\bofkusnya\b": "fokusnya", r"\barhi\b": "hari", r"\bbaahs\b": "bahas",
    }
    for pat, rep in replacements.items():
        t = re.sub(pat, rep, t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@lru_cache(maxsize=1)
def get_sentiment_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Artefak model sentimen tidak ditemukan di {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_sentiment(text: str) -> dict:
    model = get_sentiment_model()
    cleaned = preprocess_text(text)
    classes = list(model.classes_)
    probs = model.predict_proba([cleaned])[0]

    prob_map = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}
    pred_label = max(prob_map, key=prob_map.get)
    confidence = prob_map[pred_label]

    label_desc = "Progres Belajar Baik" if pred_label == "positif" else "Perlu Perhatian / Evaluasi"

    return {
        "sentiment": pred_label,
        "label_id": label_desc,
        "confidence": confidence,
        "probabilities": prob_map,
        "model_used": "calibrated-linear-svm-tfidf",
    }
