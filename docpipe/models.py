from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """A single source document after text extraction."""

    doc_id: str
    source: str
    title: str
    text: str
    content_hash: str = ""
    simhash: int = 0
    minhash: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class SearchHit:
    """A ranked chunk returned by a search query."""

    chunk_id: str
    doc_id: str
    score: float
    text: str
    source: str
    title: str
    metadata: dict[str, Any] = field(default_factory=dict)
    vector_score: float = 0.0
    lexical_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "score": round(self.score, 6),
            "vector_score": round(self.vector_score, 6),
            "lexical_score": round(self.lexical_score, 6),
            "text": self.text,
            "source": self.source,
            "title": self.title,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class Chunk:
    """A contiguous slice of a document, ready to be embedded."""

    chunk_id: str
    doc_id: str
    index: int
    text: str
    start: int
    end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


def make_doc_id(content_hash: str) -> str:
    """Stable document id derived from content, so re-ingestion is idempotent."""
    return content_hash[:20]


def make_chunk_id(doc_id: str, index: int, text: str) -> str:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()
    return f"{doc_id}:{index:04d}:{digest}"
