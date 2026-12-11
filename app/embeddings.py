"""Local embeddings and reranking with fastembed (ONNX, CPU-friendly, no API key)."""

from functools import lru_cache

import numpy as np

from app.config import get_settings


@lru_cache
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(get_settings().embed_model)


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(get_settings().rerank_model)


def embed_documents(texts: list[str]) -> list[np.ndarray]:
    return list(_embedder().passage_embed(texts, batch_size=get_settings().embed_batch_size))


def embed_query(text: str) -> np.ndarray:
    return next(iter(_embedder().query_embed(text)))


def rerank(query: str, texts: list[str]) -> list[float]:
    return list(_reranker().rerank(query, texts))
