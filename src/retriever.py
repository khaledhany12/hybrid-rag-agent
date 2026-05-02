from __future__ import annotations

from dataclasses import asdict
import json
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import (
    BM25_TOP_K,
    DATA_DIR,
    EMBEDDING_MODEL,
    RERANK_TOP_K,
    RERANKER_MODEL,
    STORAGE_DIR,
    VECTOR_TOP_K,
)
from .documents import DocumentChunk, load_and_chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class HybridRAGRetriever:
    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL,
        reranker_model_name: str = RERANKER_MODEL,
    ) -> None:
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.reranker = CrossEncoder(reranker_model_name)
        self.chunks: list[DocumentChunk] = []
        self.vector_index: faiss.Index | None = None
        self.bm25: BM25Okapi | None = None

    def build(self) -> None:
        self.chunks = load_and_chunk(DATA_DIR)
        texts = [chunk.text for chunk in self.chunks]

        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")

        self.vector_index = faiss.IndexFlatIP(embeddings.shape[1])
        self.vector_index.add(embeddings)
        self.bm25 = BM25Okapi([tokenize(text) for text in texts])

    def save(self) -> None:
        if self.vector_index is None or self.bm25 is None:
            raise RuntimeError("Build the retriever before saving it.")

        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.vector_index, str(STORAGE_DIR / "vectors.faiss"))
        (STORAGE_DIR / "chunks.json").write_text(
            json.dumps([asdict(chunk) for chunk in self.chunks], indent=2),
            encoding="utf-8",
        )
        with (STORAGE_DIR / "bm25.pkl").open("wb") as file:
            pickle.dump(self.bm25, file)

    def load(self) -> bool:
        vector_path = STORAGE_DIR / "vectors.faiss"
        chunks_path = STORAGE_DIR / "chunks.json"
        bm25_path = STORAGE_DIR / "bm25.pkl"

        if not vector_path.exists() or not chunks_path.exists() or not bm25_path.exists():
            return False

        self.vector_index = faiss.read_index(str(vector_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk(**chunk) for chunk in raw_chunks]
        with bm25_path.open("rb") as file:
            self.bm25 = pickle.load(file)
        return True

    def ensure_ready(self) -> None:
        if not self.load():
            self.build()
            self.save()

    def semantic_search(self, query: str, top_k: int = VECTOR_TOP_K) -> list[tuple[int, float]]:
        if self.vector_index is None:
            raise RuntimeError("Vector index is not loaded.")

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        scores, indices = self.vector_index.search(query_embedding, top_k)
        return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]

    def keyword_search(self, query: str, top_k: int = BM25_TOP_K) -> list[tuple[int, float]]:
        if self.bm25 is None:
            raise RuntimeError("BM25 index is not loaded.")

        scores = self.bm25.get_scores(tokenize(query))
        best_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(index), float(scores[index])) for index in best_indices if scores[index] > 0]

    def hybrid_candidates(self, query: str) -> list[int]:
        ranked_lists = [
            [index for index, _ in self.semantic_search(query)],
            [index for index, _ in self.keyword_search(query)],
        ]

        fused_scores: dict[int, float] = {}
        for ranked in ranked_lists:
            for rank, index in enumerate(ranked):
                fused_scores[index] = fused_scores.get(index, 0.0) + 1.0 / (60 + rank + 1)

        return [
            index
            for index, _ in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        ]

    def retrieve(self, query: str, top_k: int = RERANK_TOP_K) -> list[dict[str, object]]:
        candidate_indices = self.hybrid_candidates(query)
        if not candidate_indices:
            return []

        pairs = [(query, self.chunks[index].text) for index in candidate_indices]
        rerank_scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidate_indices, rerank_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]

        return [
            {
                "chunk_id": self.chunks[index].chunk_id,
                "source": self.chunks[index].source,
                "text": self.chunks[index].text,
                "rerank_score": float(score),
            }
            for index, score in ranked
        ]
