from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .chunk import Chunker, chunk_text
from .config import Settings
from .pipeline import Ingestor, IngestStats
from .synth import evaluate_retrieval, generate_corpus


def _corpus_text(
    manifest: dict[str, Any], corpus_dir: Path, target_mb: float = 8.0
) -> str:
    parts: list[str] = []
    total = 0
    for document in manifest["documents"]:
        if document["format"] != "txt":
            continue
        path = corpus_dir / document["path"]
        text = path.read_text(encoding="utf-8", errors="ignore")
        parts.append(text)
        total += len(text.encode("utf-8"))
        if total >= target_mb * 1e6:
            break
    base = "\n\n".join(parts)
    if not base:
        return "Empty corpus. " * 100_000
    factor = max(1, int((target_mb * 1e6) / max(1, len(base.encode("utf-8")))))
    return (base + "\n\n") * factor


def _time_best(fn: Callable[[], Any], iterations: int) -> tuple[float, Any]:
    best = float("inf")
    result: Any = None
    for _ in range(iterations):
        started = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - started)
    return best, result


def benchmark_chunkers(
    text: str, chunk_size: int, overlap: int, iterations: int = 3
) -> dict[str, Any]:
    size_mb = len(text.encode("utf-8")) / 1e6
    python_time, python_chunks = _time_best(
        lambda: chunk_text(text, chunk_size, overlap), iterations
    )

    native = Chunker(chunk_size, overlap, use_native=True)
    native_available = native.backend == "native"
    native_time: float | None = None
    native_chunks: list[tuple[int, int, str]] = []
    parity = False
    if native_available:
        native_time, native_chunks = _time_best(
            lambda: native.chunk(text), iterations
        )
        sample = text[:200_000]
        parity = chunk_text(sample, chunk_size, overlap) == native.chunk(sample)

    return {
        "input_mb": round(size_mb, 2),
        "iterations": iterations,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "python_seconds": round(python_time, 4),
        "python_mb_s": round(size_mb / python_time, 2),
        "python_chunks": len(python_chunks),
        "native_available": native_available,
        "native_seconds": round(native_time, 4) if native_time else None,
        "native_mb_s": round(size_mb / native_time, 2) if native_time else None,
        "native_chunks": len(native_chunks),
        "speedup": round(python_time / native_time, 2) if native_time else None,
        "parity": parity,
    }


def _progress_printer() -> Callable[[IngestStats], None]:
    def callback(stats: IngestStats) -> None:
        print(
            f"\r  {stats.documents} docs | {stats.chunks} chunks | "
            f"{stats.docs_per_sec:.1f} docs/s",
            end="",
            flush=True,
        )

    return callback


def run_benchmark(
    settings: Settings,
    docs: int = 200,
    seed: int = 42,
    regenerate: bool = False,
    k: int = 5,
    output_dir: Path | str = Path("bench"),
    quiet: bool = False,
) -> dict[str, Any]:
    corpus_dir = settings.data_dir / "corpus"
    manifest_path = corpus_dir / "manifest.json"
    if regenerate or not manifest_path.exists():
        if not quiet:
            print(f"Generating {docs} synthetic documents in {corpus_dir} ...")
        manifest = generate_corpus(corpus_dir, n_docs=docs, seed=seed)
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # A benchmark is destructive by design: start from a clean index so the
    # numbers are comparable even if the embedder (and therefore dim) changed.
    settings.reset_index()
    ingestor = Ingestor(settings)

    if not quiet:
        print(
            f"Ingesting with embedder={ingestor.embedder.name} "
            f"dim={ingestor.embedder.dim} chunker={ingestor.chunker.backend}"
        )
    stats = ingestor.ingest(
        [corpus_dir], progress=None if quiet else _progress_printer()
    )
    if not quiet:
        print()

    retrieval = evaluate_retrieval(ingestor.search, manifest["queries"], k=k)
    big_text = _corpus_text(manifest, corpus_dir)
    chunker = benchmark_chunkers(
        big_text, settings.chunk_size, settings.chunk_overlap
    )

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "embedder": ingestor.embedder.name,
            "embedding_dim": ingestor.embedder.dim,
            "chunker": ingestor.chunker.backend,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "workers": settings.workers,
            "batch_size": settings.batch_size,
            "hybrid_weight": settings.hybrid_weight,
        },
        "corpus": {
            "seed": manifest.get("seed"),
            "documents": manifest.get("generated_documents"),
            "unique_documents": manifest.get("unique_documents"),
            "duplicates": manifest.get("duplicates"),
            "formats": manifest.get("formats"),
            "bytes": manifest.get("total_bytes"),
        },
        "ingest": stats.summary(),
        "retrieval": retrieval,
        "chunker": chunker,
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = render_markdown(results)
    (output / "results.md").write_text(markdown, encoding="utf-8")
    ingestor.close()
    return results


def render_markdown(results: dict[str, Any]) -> str:
    ingest = results["ingest"]
    retrieval = results["retrieval"]
    chunker = results["chunker"]
    settings = results["settings"]
    corpus = results["corpus"]

    native_rows = ""
    if chunker["native_available"]:
        native_rows = (
            f"| C++ (ctypes) | {chunker['native_seconds']} s | "
            f"{chunker['native_mb_s']} MB/s | {chunker['native_chunks']} |\n"
        )
    return f"""# docpipe benchmark

Generated: {results['generated_at']}

## Configuration

| Setting | Value |
| --- | --- |
| Embedder | `{settings['embedder']}` (dim {settings['embedding_dim']}) |
| Chunker | `{settings['chunker']}` |
| Chunk size / overlap | {settings['chunk_size']} / {settings['chunk_overlap']} chars |
| Workers / batch size | {settings['workers']} / {settings['batch_size']} |
| Corpus | {corpus['documents']} files, {corpus['bytes'] / 1e6:.1f} MB, formats {', '.join(corpus['formats'])} |
| Near-duplicates injected | {corpus['duplicates']} |

## Ingestion

| Metric | Value |
| --- | --- |
| Documents indexed | {ingest['documents']} |
| Skipped (already indexed) | {ingest['skipped']} |
| Near-duplicates removed | {ingest['duplicates']} |
| Failed | {ingest['failed']} |
| Chunks produced | {ingest['chunks']} |
| Throughput | **{ingest['docs_per_sec']} docs/s**, {ingest['chunks_per_sec']} chunks/s, {ingest['mb_per_sec']} MB/s |
| Wall time | {ingest['total_seconds']} s |
| Embedding time | {ingest['embed_seconds']} s |
| Store time | {ingest['store_seconds']} s |

## Retrieval quality (k={retrieval['k']})

| Metric | Value |
| --- | --- |
| Precision@{retrieval['k']} | {retrieval['precision_at_k']} |
| Hit rate@{retrieval['k']} | {retrieval['hit_rate']} |
| Precision@1 | {retrieval['precision_at_1']} |
| MRR | {retrieval['mrr']} |

## Chunker throughput ({chunker['input_mb']} MB input, best of {chunker['iterations']})

| Implementation | Time | Throughput | Chunks |
| --- | --- | --- | --- |
| Python | {chunker['python_seconds']} s | {chunker['python_mb_s']} MB/s | {chunker['python_chunks']} |
{native_rows}
{f"C++ speedup: **{chunker['speedup']}x**. Offsets match Python: `{chunker['parity']}`." if chunker['native_available'] else "Native chunker not built; run `docpipe build-native`."}
"""
