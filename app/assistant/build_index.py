"""
Skrip Offline untuk Membangun Vector Database FAISS (`artifacts/rag_index.faiss` & `artifacts/rag_chunks.json`)
dari `app/assistant/knowledge_base.json` menggunakan Google Gemini Embedding.

Jalankan dari root proyek:
    .\\venv\\Scripts\\python.exe -m app.assistant.build_index
"""

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from google import genai
from google.genai import types

from .config import (
    KNOWLEDGE_BASE_PATH,
    RAG_CHUNKS_PATH,
    RAG_INDEX_PATH,
    get_assistant_settings,
)


def build_faiss_index(
    kb_path: Path = KNOWLEDGE_BASE_PATH,
    index_path: Path = RAG_INDEX_PATH,
    chunks_path: Path = RAG_CHUNKS_PATH,
) -> int:
    """Meng-embed seluruh chunk knowledge base ke vektor L2-normalized lalu menyimpan index FAISS."""
    settings = get_assistant_settings()
    if not settings.is_configured:
        raise RuntimeError(
            "GEMINI_API_KEY belum diset di .env. Isi GEMINI_API_KEY sebelum membangun index FAISS."
        )

    chunks: list[dict[str, Any]] = json.loads(kb_path.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError(f"Knowledge base kosong di: {kb_path}")

    client = genai.Client(api_key=settings.gemini_api_key)
    vectors: list[list[float]] = []

    for chunk in chunks:
        doc_text = f"{chunk['title']}\n{chunk['content']}"
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=doc_text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                title=chunk["title"],
                output_dimensionality=settings.embedding_dim,
            ),
        )
        if not response.embeddings or not response.embeddings[0].values:
            raise RuntimeError(f"Embedding kosong untuk chunk: {chunk['chunk_id']}")
        vectors.append(list(response.embeddings[0].values))

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(chunks), settings.embedding_dim):
        raise RuntimeError(
            f"Dimensi matriks embedding tidak sesuai: {matrix.shape} vs "
            f"({len(chunks)}, {settings.embedding_dim})"
        )

    # Normalisasi L2 agar IndexFlatIP menghitung Cosine Similarity eksak
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(settings.embedding_dim)
    index.add(matrix)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    payload = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    chunks_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return len(chunks)


def main() -> None:
    count = build_faiss_index()
    print(f"Berhasil membangun FAISS index untuk {count} chunk:")
    print(f"- Index : {RAG_INDEX_PATH}")
    print(f"- Chunks: {RAG_CHUNKS_PATH}")


if __name__ == "__main__":
    main()
