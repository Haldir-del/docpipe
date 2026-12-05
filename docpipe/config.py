from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration.

    Every field can be overridden with a ``DOCPIPE_*`` environment variable or
    programmatically (``Settings.from_env(chunk_size=800)``).
    """

    data_dir: Path = Path("data")
    # ~600 chars is a pragmatic fit for 128-token transformer models. Lower it
    # to ~480 for strict truncation-free encoding, or raise it for models with a
    # longer context window.
    chunk_size: int = 600
    chunk_overlap: int = 80
    workers: int = 4
    batch_size: int = 64
    embedder: str = "auto"  # auto | tfidf | fastembed | openai
    embed_model: str | None = None
    embed_dim: int = 4096
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    hybrid_weight: float = 0.35
    dedup_threshold: int = 8
    dedup_jaccard: float = 0.65
    max_per_doc: int = 1
    native: bool = True
    force: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "docpipe.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def native_dir(self) -> Path:
        return Path(__file__).resolve().parent / "_native"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def reset_index(self) -> int:
        """Delete the SQLite index and its WAL sidecars. Returns paths removed."""
        removed = 0
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(self.db_path) + suffix)
            if path.exists():
                path.unlink()
                removed += 1
        return removed

    def validated(self) -> "Settings":
        if self.chunk_size < 64:
            raise ValueError("chunk_size must be >= 64")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if self.chunk_overlap >= self.chunk_size // 2:
            # Keep guaranteed forward progress and bounded chunk counts.
            overlap = max(0, self.chunk_size // 2 - 1)
            return replace(self, chunk_overlap=overlap)
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        return self

    @classmethod
    def from_env(cls, **overrides: Any) -> "Settings":
        base = cls(
            data_dir=Path(os.getenv("DOCPIPE_DATA_DIR", "data")),
            chunk_size=_env_int("DOCPIPE_CHUNK_SIZE", 600),
            chunk_overlap=_env_int("DOCPIPE_CHUNK_OVERLAP", 80),
            workers=_env_int("DOCPIPE_WORKERS", 4),
            batch_size=_env_int("DOCPIPE_BATCH_SIZE", 64),
            embedder=os.getenv("DOCPIPE_EMBEDDER", "auto"),
            embed_model=os.getenv("DOCPIPE_EMBED_MODEL") or None,
            embed_dim=_env_int("DOCPIPE_EMBED_DIM", 4096),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            hybrid_weight=_env_float("DOCPIPE_HYBRID_WEIGHT", 0.35),
            dedup_threshold=_env_int("DOCPIPE_DEDUP_THRESHOLD", 8),
            dedup_jaccard=_env_float("DOCPIPE_DEDUP_JACCARD", 0.65),
            max_per_doc=_env_int("DOCPIPE_MAX_PER_DOC", 1),
            native=os.getenv("DOCPIPE_NATIVE", "1") not in {"0", "false", "False"},
            force=os.getenv("DOCPIPE_FORCE", "0") in {"1", "true", "True"},
        )
        return replace(base, **overrides).validated()
