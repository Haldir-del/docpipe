"""docpipe - high-throughput document ingestion for AI.

Public API is intentionally small:

    from docpipe import Settings, Ingestor

    settings = Settings()
    stats = Ingestor(settings).ingest(["data/corpus"])
    hits = Ingestor(settings).search("confidentiality clause", k=5)
"""

from __future__ import annotations

from .config import Settings
from .pipeline import Ingestor, IngestStats, SearchHit
from .models import Chunk, Document

__all__ = [
    "Settings",
    "Ingestor",
    "IngestStats",
    "SearchHit",
    "Chunk",
    "Document",
]

__version__ = "0.1.0"
