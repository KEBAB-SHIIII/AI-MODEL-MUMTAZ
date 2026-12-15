from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "sentiment_model.pkl"

_RAW_REPLACEMENTS = (
    (r"\bblm\b", "belum"),
    (r"\btdk\b", "tidak"),
    (r"\bmsh\b", "masih"),
    (r"\bmaish\b", "masih"),
    (r"\bussah\b", "susah"),
    (r"\bperul\b", "perlu"),
    (r"\bdiulg\b", "diulang"),
    (r"\biudlg\b", "diulang"),
    (r"\bkdl\b", "kendala"),
    (r"\bkdg\b", "kadang"),
    (r"\bdgn\b", "dengan"),
    (r"\bfks\b", "fokus"),
    (r"\bmtr\b", "materi"),
    (r"\bmtarei\b", "materi"),
    (r"\bnlcr\b", "lancar"),
    (r"\bsbeagian\b", "sebagian"),
    (r"\bpham\b", "paham"),
    (r"\bmuali\b", "mulai"),
    (r"\bsrg\b", "sering"),
    (r"\bslh\b", "salah"),
    (r"\bbasgu\b", "bagus"),
    (r"\bofkusnya\b", "fokusnya"),
    (r"\barhi\b", "hari"),
    (r"\bbaahs\b", "bahas"),
)
_REPLACEMENT_RULES = tuple(
    (re.compile(pattern), replacement) for pattern, replacement in _RAW_REPLACEMENTS
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Normalisasi singkatan/typo umum dan bersihkan tanda baca agar seragam dengan notebook training."""
    t = str(text).lower()
    for pattern, rep in _REPLACEMENT_RULES:
        t = pattern.sub(rep, t)
    t = _NON_ALNUM_RE.sub(" ", t)
    return _MULTI_SPACE_RE.sub(" ", t).strip()


@lru_cache(maxsize=1)
def get_sentiment_model():
    """Memuat artefak model sentimen 1 kali ke memori."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artefak model sentimen tidak ditemukan di {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


def is_sentiment_model_ready() -> bool:
    """Mengembalikan True apabila artefak model sentimen termuat dan siap dipakai."""
    try:
        return get_sentiment_model() is not None
    except Exception:
        return False


def predict_sentiment_batch(texts: Sequence[str]) -> list[dict[str, Any]]:
    """Menjalankan inferensi sentimen secara tervektorisasi untuk satu batch teks catatan."""
    if not texts:
        return []

    model = get_sentiment_model()
    cleaned_list = [preprocess_text(text) for text in texts]
    classes = [str(cls) for cls in model.classes_]
    probs_matrix = model.predict_proba(cleaned_list)

    results: list[dict[str, Any]] = []
    for probs in probs_matrix:
        prob_map = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs)}
        pred_label = max(prob_map, key=lambda label: prob_map[label])
        confidence = prob_map[pred_label]
        label_desc = (
            "Progres Belajar Baik"
            if pred_label == "positif"
            else "Perlu Perhatian / Evaluasi"
        )
        results.append(
            {
                "sentiment": pred_label,
                "label_id": label_desc,
                "confidence": confidence,
                "probabilities": prob_map,
                "model_used": "calibrated-linear-svm-tfidf",
            }
        )
    return results


def predict_sentiment(text: str) -> dict[str, Any]:
    """Menjalankan inferensi sentimen untuk satu teks catatan pertemuan."""
    return predict_sentiment_batch([text])[0]
