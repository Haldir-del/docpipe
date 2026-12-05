from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import Ingestor

logger = logging.getLogger("uvicorn.error")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    source_prefix: str | None = None


class IngestRequest(BaseModel):
    path: str = Field(min_length=1)
    force: bool = False


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = (settings or Settings.from_env()).validated()
    ingestor = Ingestor(settings)
    jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        try:
            ingestor.close()
        except Exception:
            pass

    app = FastAPI(title="docpipe", version="0.1.0", lifespan=lifespan)
    static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @app.middleware("http")
    async def log_unmatched(request: Request, call_next):
        """Log unknown routes with their User-Agent.

        Local AI tools and browser extensions often probe ports for
        OpenAI-compatible endpoints. Logging the caller makes those probes
        diagnosable instead of mysterious 404s.
        """
        response = await call_next(request)
        if response.status_code == 404:
            logger.warning(
                "404 %s %s ua=%r referer=%r",
                request.method,
                request.url.path,
                request.headers.get("user-agent"),
                request.headers.get("referer"),
            )
        return response

    def _snapshot(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            snapshot = dict(job)
        started = snapshot.get("started_at") or snapshot["created_at"]
        snapshot["elapsed_seconds"] = round(time.time() - started, 2)
        return snapshot

    def _start_job(path: Path, force: bool) -> str:
        job_id = uuid.uuid4().hex[:12]
        with jobs_lock:
            jobs[job_id] = {
                "id": job_id,
                "status": "queued",
                "path": str(path),
                "force": force,
                "created_at": time.time(),
                "started_at": None,
                "finished_at": None,
                "progress": None,
                "stats": None,
                "error": None,
            }

        def progress(stats) -> None:
            with jobs_lock:
                jobs[job_id]["progress"] = stats.summary()

        def run() -> None:
            with jobs_lock:
                jobs[job_id]["status"] = "running"
                jobs[job_id]["started_at"] = time.time()
            try:
                stats = ingestor.ingest([path], force=force, progress=progress)
                with jobs_lock:
                    jobs[job_id].update(
                        status="done",
                        stats=stats.summary(),
                        finished_at=time.time(),
                    )
            except Exception as exc:  # pragma: no cover - defensive
                with jobs_lock:
                    jobs[job_id].update(
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                        finished_at=time.time(),
                    )

        threading.Thread(target=run, daemon=True, name=f"ingest-{job_id}").start()
        return job_id

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        if static_index.exists():
            return static_index.read_text(encoding="utf-8")
        return "<h1>docpipe</h1><p>UI assets not found.</p>"

    @app.get("/api/health")
    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "embedder": ingestor.embedder.name,
            "embedding_dim": ingestor.embedder.dim,
            "chunker": ingestor.chunker.backend,
        }

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        return ingestor.stats()

    @app.post("/api/search")
    def search(request: SearchRequest) -> dict[str, Any]:
        started = time.perf_counter()
        hits = ingestor.search(
            request.query, k=request.k, source_prefix=request.source_prefix
        )
        return {
            "query": request.query,
            "k": request.k,
            "took_ms": round((time.perf_counter() - started) * 1000, 2),
            "hits": [hit.to_dict() for hit in hits],
        }

    @app.post("/api/ingest")
    def ingest(request: IngestRequest) -> dict[str, Any]:
        path = Path(request.path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Path not found: {path}")
        job_id = _start_job(path, request.force)
        return {"job_id": job_id}

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        destination = settings.uploads_dir / uuid.uuid4().hex[:8]
        destination.mkdir(parents=True, exist_ok=True)
        saved = 0
        for upload_file in files:
            safe_name = Path(upload_file.filename or "upload.bin").name
            data = await upload_file.read()
            if not data:
                continue
            (destination / safe_name).write_bytes(data)
            saved += 1
        if not saved:
            raise HTTPException(status_code=400, detail="No non-empty files received")
        job_id = _start_job(destination, force=False)
        return {
            "job_id": job_id,
            "path": str(destination),
            "files": saved,
        }

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, Any]:
        return _snapshot(job_id)

    return app
