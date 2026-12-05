from __future__ import annotations

import numpy as np
import pytest

from docpipe.models import Chunk, Document
from docpipe.store import VectorStore


def _document(doc_id: str, source: str, title: str = "Doc") -> Document:
    return Document(
        doc_id=doc_id,
        source=source,
        title=title,
        text="text",
        content_hash=doc_id,
        simhash=1,
        metadata={},
    )


def _chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}-{index}",
        doc_id=doc_id,
        index=index,
        text=text,
        start=0,
        end=len(text),
        metadata={},
    )


def test_store_search_and_source_filter(tmp_path) -> None:
    store = VectorStore(tmp_path / "index.db", dim=3)
    store.upsert_document(_document("a", "legal/a.txt"))
    store.upsert_document(_document("b", "medical/b.txt"))
    store.replace_chunks(
        "a",
        [_chunk("a", 0, "confidentiality agreement")],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )
    store.replace_chunks(
        "b",
        [_chunk("b", 0, "chest pain report")],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )

    hits = store.search(np.array([1.0, 0.0, 0.0]), "confidentiality", k=5)
    assert hits and hits[0].doc_id == "a"

    filtered = store.search(
        np.array([1.0, 0.0, 0.0]), "confidentiality", k=5, source_prefix="medical/"
    )
    assert filtered and all(hit.source.startswith("medical/") for hit in filtered)
    store.close()


def test_store_limits_chunks_per_document(tmp_path) -> None:
    store = VectorStore(tmp_path / "index.db", dim=2)
    store.upsert_document(_document("a", "a.txt"))
    store.upsert_document(_document("b", "b.txt"))
    store.replace_chunks(
        "a",
        [_chunk("a", 0, "one"), _chunk("a", 1, "two")],
        np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    )
    store.replace_chunks(
        "b",
        [_chunk("b", 0, "three")],
        np.array([[0.9, 0.1]], dtype=np.float32),
    )
    hits = store.search(np.array([1.0, 0.0]), "one", k=3, max_per_doc=1)
    assert len(hits) == 2
    assert len({hit.doc_id for hit in hits}) == 2
    store.close()


def test_store_rejects_dimension_mismatch(tmp_path) -> None:
    path = tmp_path / "index.db"
    store = VectorStore(path, dim=4)
    store.close()
    with pytest.raises(RuntimeError):
        VectorStore(path, dim=8)


def test_store_replace_chunks_is_idempotent(tmp_path) -> None:
    store = VectorStore(tmp_path / "index.db", dim=2)
    store.upsert_document(_document("a", "a.txt"))
    store.replace_chunks(
        "a", [_chunk("a", 0, "old")], np.array([[1.0, 0.0]], dtype=np.float32)
    )
    store.replace_chunks(
        "a", [_chunk("a", 0, "new")], np.array([[0.0, 1.0]], dtype=np.float32)
    )
    assert store.stats()["chunks"] == 1
    hits = store.search(np.array([0.0, 1.0]), "new", k=1)
    assert hits[0].text == "new"
    store.close()
