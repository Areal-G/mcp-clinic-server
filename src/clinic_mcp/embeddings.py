"""Text embeddings, computed locally with fastembed (ONNX, CPU). No API key, no network after the model download.

BAAI/bge-small-en-v1.5: 384 dimensions, ~67 MB. bge models expect a short instruction in front of queries (not
passages) for retrieval; fastembed's `query_embed` adds it.
"""

from __future__ import annotations

import threading
from typing import Protocol

import anyio.to_thread
import numpy as np

DIMENSIONS = 384


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """Loads the model on first use; thread-safe, so queries can run in worker threads."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: object | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get(self) -> object:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self._model_name, cache_dir=self._cache_dir)
            return self._model

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        model = self._get()
        vectors = model.passage_embed(texts)  # type: ignore[attr-defined]
        return [_unit(vector) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._get()
        (vector,) = list(model.query_embed([text]))  # type: ignore[attr-defined]
        return _unit(vector)


def _unit(vector: object) -> list[float]:
    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (DIMENSIONS,):
        raise ValueError(f"Expected a {DIMENSIONS}-dimension embedding, got shape {array.shape}.")
    norm = float(np.linalg.norm(array))
    unit: list[float] = (array / norm).tolist() if norm else array.tolist()
    return unit


async def embed_query(embedder: Embedder, text: str) -> list[float]:
    """Embedding is CPU work (a few ms); it runs in a worker thread so the event loop keeps serving."""
    return await anyio.to_thread.run_sync(embedder.embed_query, text)
