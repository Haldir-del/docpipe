from __future__ import annotations

import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .chunk import Chunker
from .clean import is_near_duplicate
from .config import Settings
from .embed import Embedder, get_embedder
from .extract import discover_files, extract_document
from .models import Chunk, Document, SearchHit, make_chunk_id, make_doc_id
from .store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    files_seen: int = 0
    documents: int = 0
    skipped: int = 0
    duplicates: int = 0
    failed: int = 0
    chunks: int = 0
    bytes: int = 0
    extract_seconds: float = 0.0
    chunk_seconds: float = 0.0
    embed_seconds: float = 0.0
    store_seconds: float = 0.0
    total_seconds: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def docs_per_sec(self) -> float:
        return self.documents / self.total_seconds if self.total_seconds else 0.0

    @property
    def chunks_per_sec(self) -> float:
        return self.chunks / self.total_seconds if self.total_seconds else 0.0

    @property
    def mb_per_sec(self) -> float:
        return (self.bytes / 1e6) / self.total_seconds if self.total_seconds else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "files_seen": self.files_seen,
            "documents": self.documents,
            "skipped": self.skipped,
            "duplicates": self.duplicates,
            "failed": self.failed,
            "chunks": self.chunks,
            "mb": round(self.bytes / 1e6, 2),
            "docs_per_sec": round(self.docs_per_sec, 2),
            "chunks_per_sec": round(self.chunks_per_sec, 2),
            "mb_per_sec": round(self.mb_per_sec, 3),
            "extract_seconds": round(self.extract_seconds, 3),
            "chunk_seconds": round(self.chunk_seconds, 3),
            "embed_seconds": round(self.embed_seconds, 3),
            "store_seconds": round(self.store_seconds, 3),
            "total_seconds": round(self.total_seconds, 3),
            "errors": self.errors[:20],
        }


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_timed(path: Path) -> tuple[Document, float]:
    started = time.perf_counter()
    document = extract_document(path)
    return document, time.perf_counter() - started


class Ingestor:
    """End-to-end ingestion and retrieval facade."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = (settings or Settings.from_env()).validated()
        self.settings.ensure_dirs()
        self.embedder: Embedder = get_embedder(self.settings)
        self.store = VectorStore(self.settings.db_path, dim=self.embedder.dim)
        self.chunker = Chunker(
            max_chars=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
            use_native=self.settings.native,
        )
        self._ingest_lock = threading.Lock()
        self._embed_lock = threading.Lock()
        log.info(
            "Ingestor ready: embedder=%s dim=%d chunker=%s",
            self.embedder.name,
            self.embedder.dim,
            self.chunker.backend,
        )

    # --------------------------------------------------------------- ingest
    def ingest(
        self,
        paths: list[str | Path],
        progress: Callable[[IngestStats], None] | None = None,
        force: bool | None = None,
    ) -> IngestStats:
        # A single writer keeps dedup checks and checkpointing consistent when
        # the API receives concurrent ingestion jobs.
        with self._ingest_lock:
            return self._ingest_impl(paths, progress=progress, force=force)

    def _ingest_impl(
        self,
        paths: list[str | Path],
        progress: Callable[[IngestStats], None] | None = None,
        force: bool | None = None,
    ) -> IngestStats:
        force = self.settings.force if force is None else force
        started_at = time.perf_counter()
        files = discover_files(paths)
        stats = IngestStats(files_seen=len(files))
        existing_fingerprints = self.store.existing_fingerprints()

        pending: list[tuple[Document, list[Chunk]]] = []
        pending_chunks = 0
        last_progress = 0.0

        def flush() -> None:
            nonlocal pending, pending_chunks
            if not pending:
                return
            texts = [chunk.text for _, chunks in pending for chunk in chunks]
            try:
                embed_started = time.perf_counter()
                with self._embed_lock:
                    vectors = self.embedder.embed_documents(texts)
                stats.embed_seconds += time.perf_counter() - embed_started
            except Exception as exc:  # pragma: no cover - API/network failures
                log.exception("Embedding batch failed")
                stats.failed += len(pending)
                stats.errors.append(
                    {"source": "<batch>", "error": f"{type(exc).__name__}: {exc}"}
                )
                pending = []
                pending_chunks = 0
                return

            store_started = time.perf_counter()
            offset = 0
            for document, chunks in pending:
                self.store.upsert_document(document)
                self.store.replace_chunks(
                    document.doc_id,
                    chunks,
                    vectors[offset : offset + len(chunks)],
                )
                offset += len(chunks)
                stats.documents += 1
                stats.chunks += len(chunks)
                stats.bytes += int(document.metadata.get("size_bytes", 0) or 0)
            stats.store_seconds += time.perf_counter() - store_started
            pending = []
            pending_chunks = 0

        with ThreadPoolExecutor(max_workers=self.settings.workers) as pool:
            futures = {}
            for path in files:
                digest = _hash_file(path)
                doc_id = make_doc_id(digest)
                if not force and self.store.has_document(doc_id, digest):
                    stats.skipped += 1
                    continue
                futures[pool.submit(_extract_timed, path)] = path

            for future in as_completed(futures):
                path = futures[future]
                try:
                    document, extract_seconds = future.result()
                except Exception as exc:
                    stats.failed += 1
                    stats.errors.append(
                        {"source": str(path), "error": f"{type(exc).__name__}: {exc}"}
                    )
                    continue
                stats.extract_seconds += extract_seconds

                # If a source file changed, drop the previous version so the
                # index mirrors the filesystem instead of accumulating ghosts.
                previous = self.store.doc_id_for_source(document.source)
                if previous and previous != document.doc_id:
                    previous_fingerprint = self.store.document_fingerprint(previous)
                    self.store.delete_document(previous)
                    if (
                        previous_fingerprint is not None
                        and previous_fingerprint in existing_fingerprints
                    ):
                        existing_fingerprints.remove(previous_fingerprint)

                if not force and is_near_duplicate(
                    document.simhash,
                    document.minhash,
                    existing_fingerprints,
                    self.settings.dedup_threshold,
                    self.settings.dedup_jaccard,
                ):
                    stats.duplicates += 1
                    continue
                existing_fingerprints.append((document.simhash, document.minhash))

                chunk_started = time.perf_counter()
                triples = self.chunker.chunk(document.text)
                stats.chunk_seconds += time.perf_counter() - chunk_started
                if not triples:
                    stats.failed += 1
                    stats.errors.append(
                        {"source": str(path), "error": "No chunks produced"}
                    )
                    continue

                chunks = [
                    Chunk(
                        chunk_id=make_chunk_id(document.doc_id, index, text),
                        doc_id=document.doc_id,
                        index=index,
                        text=text,
                        start=start,
                        end=end,
                        metadata={"title": document.title},
                    )
                    for index, (start, end, text) in enumerate(triples)
                ]
                pending.append((document, chunks))
                pending_chunks += len(chunks)

                if pending_chunks >= self.settings.batch_size * 2:
                    flush()

                if progress is not None and time.perf_counter() - last_progress >= 0.5:
                    last_progress = time.perf_counter()
                    try:
                        progress(stats)
                    except Exception:  # pragma: no cover - UI callbacks are best effort
                        log.debug("progress callback failed", exc_info=True)

        flush()
        stats.total_seconds = time.perf_counter() - started_at
        return stats

    # --------------------------------------------------------------- search
    def search(
        self, query: str, k: int = 5, source_prefix: str | None = None
    ) -> list[SearchHit]:
        if not query.strip():
            return []
        with self._embed_lock:
            vector = self.embedder.embed_query(query)
        return self.store.search(
            vector,
            query,
            k=k,
            source_prefix=source_prefix,
            hybrid_weight=self.settings.hybrid_weight,
            max_per_doc=self.settings.max_per_doc,
        )

    def stats(self) -> dict[str, Any]:
        info = self.store.stats()
        info.update(
            {
                "embedder": self.embedder.name,
                "embedding_dim": self.embedder.dim,
                "chunker": self.chunker.backend,
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "data_dir": str(self.settings.data_dir),
            }
        )
        return info

    def reset(self) -> None:
        self.store.reset()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Ingestor":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
