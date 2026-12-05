from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .clean import STOPWORDS, decode_minhash, encode_minhash
from .models import Chunk, Document, SearchHit

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    source       TEXT NOT NULL,
    title        TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    simhash      TEXT NOT NULL,
    minhash      TEXT NOT NULL DEFAULT '',
    text_chars   INTEGER NOT NULL,
    metadata     TEXT NOT NULL,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    idx       INTEGER NOT NULL,
    text      TEXT NOT NULL,
    start     INTEGER NOT NULL,
    end       INTEGER NOT NULL,
    metadata  TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""

_TOKEN_RE = re.compile(r"[\wáéíóúüñÁÉÍÓÚÜÑ]+", re.UNICODE)


class VectorStore:
    """SQLite-backed metadata store plus an in-memory cosine index.

    This is intentionally boring and dependency-free: one SQLite file holds
    documents and chunk vectors; the search path loads a contiguous float32
    matrix and uses BLAS for exact cosine search. For tens of thousands of
    chunks this is fast and simple. The ``VectorStore`` interface is the seam
    where you would drop in pgvector/Qdrant/Milvus for larger corpora.
    """

    def __init__(self, db_path: Path | str, dim: int) -> None:
        self.db_path = Path(db_path)
        self.dim = int(dim)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "minhash" not in columns:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN minhash TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()
        self._version = 0
        self._cached_version = -1
        self._matrix: np.ndarray | None = None
        self._rows: list[sqlite3.Row] = []
        self._docs: dict[str, sqlite3.Row] = {}
        self._token_sets: list[set[str]] = []
        self._init_meta()

    # ------------------------------------------------------------------ meta
    def _init_meta(self) -> None:
        stored = self.get_meta("embedder_dim")
        if stored is not None and int(stored) != self.dim:
            raise RuntimeError(
                f"Index was built with embedding dim={stored}, but the current "
                f"embedder produces dim={self.dim}. Run `docpipe reset` or set "
                "DOCPIPE_DATA_DIR to a fresh directory."
            )
        self.set_meta("embedder_dim", str(self.dim))

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            self._conn.commit()

    # ------------------------------------------------------------- documents
    def has_document(self, doc_id: str, content_hash: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT content_hash FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return bool(row and row["content_hash"] == content_hash)

    def existing_fingerprints(self) -> list[tuple[int, tuple[int, ...]]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT simhash, minhash FROM documents"
            ).fetchall()
            return [
                (int(row["simhash"], 16), decode_minhash(row["minhash"]))
                for row in rows
                if row["simhash"]
            ]

    def doc_id_for_source(self, source: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id FROM documents WHERE source = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (source,),
            ).fetchone()
            return row["doc_id"] if row else None

    def document_fingerprint(
        self, doc_id: str
    ) -> tuple[int, tuple[int, ...]] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT simhash, minhash FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if not row or not row["simhash"]:
                return None
            return int(row["simhash"], 16), decode_minhash(row["minhash"])

    def upsert_document(self, document: Document) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents
                    (doc_id, source, title, content_hash, simhash, minhash,
                     text_chars, metadata, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source = excluded.source,
                    title = excluded.title,
                    content_hash = excluded.content_hash,
                    simhash = excluded.simhash,
                    minhash = excluded.minhash,
                    text_chars = excluded.text_chars,
                    metadata = excluded.metadata
                """,
                (
                    document.doc_id,
                    document.source,
                    document.title,
                    document.content_hash,
                    format(document.simhash, "016x"),
                    encode_minhash(document.minhash),
                    len(document.text),
                    json.dumps(document.metadata, ensure_ascii=False),
                    time.time(),
                ),
            )
            self._conn.commit()
            self._version += 1

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            self._version += 1

    def replace_chunks(
        self, doc_id: str, chunks: list[Chunk], vectors: np.ndarray
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        rows = [
            (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.index,
                chunk.text,
                chunk.start,
                chunk.end,
                json.dumps(chunk.metadata, ensure_ascii=False),
                np.asarray(vector, dtype=np.float32).tobytes(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.executemany(
                """
                INSERT INTO chunks
                    (chunk_id, doc_id, idx, text, start, end, metadata, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            self._version += 1

    # ---------------------------------------------------------------- search
    def _ensure_cache(self) -> None:
        with self._lock:
            if self._matrix is not None and self._cached_version == self._version:
                return
            rows = self._conn.execute(
                "SELECT chunk_id, doc_id, idx, text, metadata, embedding "
                "FROM chunks ORDER BY rowid"
            ).fetchall()
            docs = {
                row["doc_id"]: row
                for row in self._conn.execute(
                    "SELECT doc_id, source, title, metadata FROM documents"
                )
            }
            if rows:
                matrix = np.vstack(
                    [
                        np.frombuffer(row["embedding"], dtype=np.float32)
                        for row in rows
                    ]
                )
                if matrix.shape[1] != self.dim:
                    raise RuntimeError(
                        f"Stored vectors have dim={matrix.shape[1]}, expected {self.dim}."
                    )
            else:
                matrix = np.zeros((0, self.dim), dtype=np.float32)
            self._matrix = matrix
            self._rows = list(rows)
            self._docs = docs
            self._token_sets = [
                {
                    token
                    for token in _TOKEN_RE.findall(row["text"].lower())
                    if token not in STOPWORDS
                }
                for row in rows
            ]
            self._cached_version = self._version

    def search(
        self,
        query_vector: np.ndarray,
        query_text: str,
        k: int = 5,
        source_prefix: str | None = None,
        hybrid_weight: float = 0.35,
        max_per_doc: int = 2,
    ) -> list[SearchHit]:
        with self._lock:
            self._ensure_cache()
            matrix = self._matrix
            rows = self._rows
            docs = self._docs
            token_sets = self._token_sets

        if matrix is None or matrix.shape[0] == 0 or k <= 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm
        vector_scores = matrix @ query

        query_tokens = {
            token
            for token in _TOKEN_RE.findall(query_text.lower())
            if token not in STOPWORDS
        }
        lexical_scores = np.zeros(matrix.shape[0], dtype=np.float32)
        if query_tokens:
            query_norm = math.sqrt(len(query_tokens))
            for index, tokens in enumerate(token_sets):
                if not tokens:
                    continue
                overlap = len(query_tokens & tokens)
                if overlap:
                    lexical_scores[index] = overlap / (query_norm * math.sqrt(len(tokens)))

        weight = min(max(hybrid_weight, 0.0), 1.0)
        scores = (1.0 - weight) * vector_scores + weight * lexical_scores

        if source_prefix:
            mask = np.array(
                [
                    str(docs[row["doc_id"]]["source"]).startswith(source_prefix)
                    if row["doc_id"] in docs
                    else False
                    for row in rows
                ]
            )
            scores = np.where(mask, scores, -np.inf)

        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        per_doc: dict[str, int] = {}
        for index in order:
            if not np.isfinite(scores[index]):
                break
            row = rows[int(index)]
            seen = per_doc.get(row["doc_id"], 0)
            if max_per_doc > 0 and seen >= max_per_doc:
                continue
            per_doc[row["doc_id"]] = seen + 1
            doc = docs.get(row["doc_id"])
            metadata: dict[str, Any] = {}
            if doc is not None:
                try:
                    metadata.update(json.loads(doc["metadata"]))
                except (TypeError, ValueError):
                    pass
            try:
                metadata.update(json.loads(row["metadata"]))
            except (TypeError, ValueError):
                pass
            hits.append(
                SearchHit(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    score=float(scores[index]),
                    text=row["text"],
                    source=doc["source"] if doc is not None else "",
                    title=doc["title"] if doc is not None else "",
                    metadata=metadata,
                    vector_score=float(vector_scores[index]),
                    lexical_score=float(lexical_scores[index]),
                )
            )
            if len(hits) >= k:
                break
        return hits

    # ----------------------------------------------------------------- stats
    def stats(self) -> dict[str, Any]:
        with self._lock:
            documents = self._conn.execute(
                "SELECT COUNT(*) AS n FROM documents"
            ).fetchone()["n"]
            chunks = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
            avg = self._conn.execute(
                "SELECT AVG(LENGTH(text)) AS a FROM chunks"
            ).fetchone()["a"]
            recent = self._conn.execute(
                "SELECT source, title FROM documents ORDER BY created_at DESC LIMIT 5"
            ).fetchall()
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(self.db_path) + suffix)
            if sidecar.exists():
                db_bytes += sidecar.stat().st_size
        return {
            "documents": int(documents),
            "chunks": int(chunks),
            "avg_chunk_chars": round(float(avg or 0), 1),
            "db_bytes": int(db_bytes),
            "db_path": str(self.db_path),
            "recent_documents": [dict(row) for row in recent],
        }

    def all_chunks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id, doc_id, text, metadata FROM chunks ORDER BY rowid"
            ).fetchall()
            return [dict(row) for row in rows]

    def reset(self) -> None:
        with self._lock:
            self._conn.executescript(
                "DROP TABLE IF EXISTS chunks;"
                "DROP TABLE IF EXISTS documents;"
                "DROP TABLE IF EXISTS meta;"
            )
            self._conn.executescript(SCHEMA)
            self._conn.commit()
            self._version += 1
            self._matrix = None
            self._rows = []
            self._docs = {}
            self._token_sets = []
            self._cached_version = -1
            self._init_meta()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
