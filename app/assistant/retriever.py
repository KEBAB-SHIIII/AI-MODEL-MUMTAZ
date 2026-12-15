"""Loader & Retriever Vector Database FAISS (`IndexFlatIP` Cosine Similarity)."""

from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from google import genai
from google.genai import types

from .config import RAG_CHUNKS_PATH, RAG_INDEX_PATH, AssistantSettings, get_assistant_settings
from .schemas import RetrievedChunk


class FaissRetriever:
    """Membungkus index FAISS & metadata chunk untuk pencarian semantik lokal."""

    def __init__(
        self,
        index: Any,
        chunks: list[dict[str, Any]],
        embedding_model: str,
        embedding_dim: int,
        cache_max_size: int = 128,
    ) -> None:
        self._index = index
        self._chunks = chunks
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self._cache_max_size = max(0, cache_max_size)
        self._query_cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()

    @classmethod
    def load(
        cls,
        index_path: Path = RAG_INDEX_PATH,
        chunks_path: Path = RAG_CHUNKS_PATH,
    ) -> "FaissRetriever":
        if not index_path.exists():
            raise RuntimeError(
                f"File FAISS index tidak ditemukan di: {index_path}. "
                "Jalankan `python -m app.assistant.build_index` terlebih dahulu."
            )
        if not chunks_path.exists():
            raise RuntimeError(f"File chunk metadata tidak ditemukan di: {chunks_path}.")

        index = faiss.read_index(str(index_path))
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = list(payload.get("chunks", []))
        embedding_model = str(payload.get("embedding_model", "gemini-embedding-001"))
        embedding_dim = int(payload.get("embedding_dim", index.d))

        if index.ntotal != len(chunks):
            raise RuntimeError(
                f"Mismatch jumlah vektor FAISS ({index.ntotal}) vs chunks ({len(chunks)})."
            )
        if index.d != embedding_dim:
            raise RuntimeError(
                f"Mismatch dimensi FAISS ({index.d}) vs metadata ({embedding_dim})."
            )

        return cls(
            index=index,
            chunks=chunks,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )

    def search_by_vector(self, query_vector: list[float], top_k: int = 3) -> list[RetrievedChunk]:
        """Mencari top-k chunk paling relevan berdasarkan vektor query ternormalisasi L2."""
        vec = np.asarray([query_vector], dtype=np.float32)
        if vec.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Dimensi query embedding ({vec.shape[1]}) tidak cocok dengan index ({self.embedding_dim})."
            )
        faiss.normalize_L2(vec)
        k = max(1, min(top_k, len(self._chunks)))
        scores, indices = self._index.search(vec, k)

        results: list[RetrievedChunk] = []
        for raw_score, raw_idx in zip(scores[0], indices[0]):
            idx = int(raw_idx)
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk["chunk_id"]),
                    title=str(chunk["title"]),
                    category=str(chunk["category"]),
                    content=str(chunk["content"]),
                    score=float(raw_score),
                )
            )
        return results

    async def embed_query(
        self, query: str, settings: AssistantSettings | None = None
    ) -> list[float]:
        """Mengubah pertanyaan user menjadi vektor menggunakan Gemini Embedding (RETRIEVAL_QUERY)."""
        cfg = settings or get_assistant_settings()
        if not cfg.is_configured:
            raise RuntimeError("GEMINI_API_KEY belum dikonfigurasi.")

        cache_key = " ".join(query.strip().lower().split())
        if self._cache_max_size > 0 and cache_key and cache_key in self._query_cache:
            self._query_cache.move_to_end(cache_key)
            return list(self._query_cache[cache_key])

        client = genai.Client(api_key=cfg.gemini_api_key)
        async with client.aio as async_client:
            response = await async_client.models.embed_content(
                model=self.embedding_model,
                contents=query,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=self.embedding_dim,
                ),
            )
        if not response.embeddings or not response.embeddings[0].values:
            raise RuntimeError("Respons embedding Gemini kosong.")

        vec_tuple = tuple(float(v) for v in response.embeddings[0].values)
        if self._cache_max_size > 0 and cache_key:
            self._query_cache[cache_key] = vec_tuple
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > self._cache_max_size:
                self._query_cache.popitem(last=False)
        return list(vec_tuple)

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        settings: AssistantSettings | None = None,
    ) -> list[RetrievedChunk]:
        """Meng-embed query secara async lalu mencari top-k chunk di FAISS."""
        cfg = settings or get_assistant_settings()
        k = top_k if top_k is not None else cfg.rag_top_k
        vector = await self.embed_query(query, settings=cfg)
        return self.search_by_vector(vector, top_k=k)
