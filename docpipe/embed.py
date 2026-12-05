from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
import zlib
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .clean import STOPWORDS
from .config import Settings

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\wáéíóúüñÁÉÍÓÚÜÑ]+", re.UNICODE)

# Static multilingual Model2Vec model: ~54 docs/s on an 8-vCPU laptop CPU,
# 256 dimensions, 512 MB download. Swap to a transformer for higher quality.
DEFAULT_LOCAL_MODEL = "minishlab/potion-multilingual-128M"
_OPENAI_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class Embedder(ABC):
    """Embedding backend interface."""

    name: str = "base"

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a float32 matrix of shape (len(texts), dim), L2-normalized."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.divide(matrix, np.clip(norms, 1e-12, None), out=matrix)
    return matrix


class HashingTfidfEmbedder(Embedder):
    """Dependency-free lexical embedder (hashing trick + sublinear TF).

    It is not a neural model, but it gives a deterministic, offline baseline
    that works well for keyword-heavy corpora and for CI. Swap to ``fastembed``
    or ``openai`` for real semantic retrieval.
    """

    name = "tfidf"

    def __init__(self, dim: int = 4096) -> None:
        if dim < 64:
            raise ValueError("dim must be >= 64")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = [
                token
                for token in _TOKEN_RE.findall(text.lower())
                if token not in STOPWORDS
            ]
            if not tokens:
                continue
            counts: dict[str, float] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0.0) + 1.0
            for left, right in zip(tokens, tokens[1:]):
                bigram = f"{left} {right}"
                counts[bigram] = counts.get(bigram, 0.0) + 0.5
            for token, tf in counts.items():
                digest = zlib.crc32(token.encode("utf-8"))
                index = digest % self._dim
                sign = 1.0 if (digest >> 16) & 1 else -1.0
                out[row, index] += sign * (1.0 + math.log(tf))
        return _normalize_rows(out)


class FastEmbedEmbedder(Embedder):
    """Local ONNX embeddings via fastembed (no PyTorch, no API keys)."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: Path | str | None = None,
        batch_size: int = 64,
    ) -> None:
        from fastembed import TextEmbedding  # type: ignore

        self.model_name = model_name or DEFAULT_LOCAL_MODEL
        kwargs: dict[str, object] = {"model_name": self.model_name}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        # Static Model2Vec models (potion-*) run on numpy and ignore threads.
        if "potion" not in self.model_name.lower():
            threads = int(os.getenv("DOCPIPE_ONNX_THREADS", "0"))
            kwargs["threads"] = threads or (os.cpu_count() or 1)
        self._model = TextEmbedding(**kwargs)  # type: ignore[arg-type]
        self._batch_size = batch_size
        self._dim: int | None = None
        self.name = f"fastembed:{self.model_name}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            size = getattr(self._model, "embedding_size", None)
            if callable(size):
                size = size()
            if size is None:
                size = len(next(iter(self._model.embed(["dimension probe"]))))
            self._dim = int(size)
        return self._dim

    def _passages(self, texts: list[str]) -> list[np.ndarray]:
        try:
            return list(self._model.passage_embed(texts, batch_size=self._batch_size))
        except TypeError:
            return list(self._model.passage_embed(texts))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._passages(texts)
        return _normalize_rows(np.vstack(vectors))

    def embed_query(self, text: str) -> np.ndarray:
        try:
            vector = next(iter(self._model.query_embed([text])))
        except TypeError:
            vector = next(iter(self._model.query_embed([text])))
        return _normalize_rows(np.asarray(vector, dtype=np.float32).reshape(1, -1))[0]


class OpenAIEmbedder(Embedder):
    """OpenAI-compatible embeddings with batching, retries and backoff."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        batch_size: int = 64,
        timeout: float = 60.0,
        max_retries: int = 5,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai embedder")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = f"openai:{model}"
        self._dim = _OPENAI_DIMS.get(model)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed_documents(["dimension probe"]).shape[1])
        return self._dim

    def _request(self, texts: list[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                items = sorted(body["data"], key=lambda item: item["index"])
                return np.asarray([item["embedding"] for item in items], dtype=np.float32)
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
                    raise
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < self.max_retries - 1:
                time.sleep(min(30.0, (2**attempt) + random.random()))
        raise RuntimeError(f"OpenAI embeddings failed after retries: {last_error}")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batches = [
            self._request(texts[start : start + self.batch_size])
            for start in range(0, len(texts), self.batch_size)
        ]
        return _normalize_rows(np.vstack(batches))


def get_embedder(settings: Settings) -> Embedder:
    """Resolve the configured embedder, with a safe offline fallback."""
    choice = (settings.embedder or "auto").lower()

    if choice == "auto":
        if settings.openai_api_key:
            choice = "openai"
        else:
            try:
                import fastembed  # noqa: F401

                choice = "fastembed"
            except Exception:
                choice = "tfidf"

    if choice == "tfidf":
        return HashingTfidfEmbedder(dim=settings.embed_dim)

    if choice == "fastembed":
        try:
            return FastEmbedEmbedder(
                model_name=settings.embed_model,
                cache_dir=settings.data_dir / "models",
                batch_size=settings.batch_size,
            )
        except Exception as exc:
            if (settings.embedder or "").lower() != "auto":
                raise
            log.warning("fastembed unavailable (%s); falling back to tfidf", exc)
            return HashingTfidfEmbedder(dim=settings.embed_dim)

    if choice == "openai":
        return OpenAIEmbedder(
            api_key=settings.openai_api_key or "",
            model=settings.embed_model or "text-embedding-3-small",
            base_url=settings.openai_base_url,
            batch_size=settings.batch_size,
        )

    raise ValueError(
        f"Unknown embedder '{settings.embedder}'. Use auto, tfidf, fastembed or openai."
    )
