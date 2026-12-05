from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

from .bench import render_markdown, run_benchmark
from .config import Settings
from .pipeline import Ingestor
from .synth import generate_corpus


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        default=os.getenv("DOCPIPE_DATA_DIR", "data"),
        help="Directory for the index, corpus and model cache.",
    )
    parser.add_argument(
        "--embedder",
        default=os.getenv("DOCPIPE_EMBEDDER", "auto"),
        choices=["auto", "tfidf", "fastembed", "openai"],
        help="Embedding backend. 'auto' prefers fastembed, then tfidf.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("DOCPIPE_EMBED_MODEL") or None,
        help="Model name for fastembed or OpenAI.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.getenv("DOCPIPE_CHUNK_SIZE", "600")),
        help="Target chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("DOCPIPE_CHUNK_OVERLAP", "80")),
        help="Overlap between chunks in characters.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("DOCPIPE_WORKERS", "4")),
        help="Extraction worker threads.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("DOCPIPE_BATCH_SIZE", "64")),
        help="Embedding batch size.",
    )
    parser.add_argument(
        "--hybrid-weight",
        type=float,
        default=float(os.getenv("DOCPIPE_HYBRID_WEIGHT", "0.35")),
        help="Weight of lexical scoring in hybrid search (0 = pure vectors).",
    )
    parser.add_argument(
        "--no-native",
        action="store_true",
        help="Disable the C++ chunker even if it is built.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0)


def _settings(args: argparse.Namespace) -> Settings:
    return Settings.from_env(
        data_dir=Path(args.data_dir),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        workers=args.workers,
        batch_size=args.batch_size,
        embedder=args.embedder,
        embed_model=args.model,
        hybrid_weight=args.hybrid_weight,
        native=not args.no_native,
    )


def _configure_logging(verbose: int) -> None:
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level, format="%(levelname)s %(name)s: %(message)s"
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    settings = _settings(args)
    out = Path(args.out) if args.out else settings.data_dir / "corpus"
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    manifest = generate_corpus(out, n_docs=args.docs, seed=args.seed, formats=formats)
    print(
        f"Generated {manifest['generated_documents']} files "
        f"({manifest['unique_documents']} unique + {manifest['duplicates']} near-duplicates) "
        f"in {out}"
    )
    print(
        f"Formats: {', '.join(manifest['formats'])} | "
        f"size: {manifest['total_bytes'] / 1e6:.1f} MB"
    )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings(args)
    try:
        with Ingestor(settings) as ingestor:
            progress = None
            if not args.no_progress:

                def progress(stats) -> None:  # type: ignore[no-redef]
                    print(
                        f"\r  {stats.documents} docs | {stats.chunks} chunks | "
                        f"{stats.docs_per_sec:.1f} docs/s",
                        end="",
                        flush=True,
                    )

            stats = ingestor.ingest(args.paths, progress=progress, force=args.force)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not args.no_progress:
        print()
    print(json.dumps(stats.summary(), indent=2, ensure_ascii=False))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    settings = _settings(args)
    query = " ".join(args.query)
    with Ingestor(settings) as ingestor:
        hits = ingestor.search(
            query, k=args.k, source_prefix=args.source_prefix
        )
    if not hits:
        print("No results. Is the index empty? Run `docpipe ingest <path>`.")
        return 0
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank:>2}. {hit.score:.4f}  {hit.title}")
        print(f"    {hit.source}")
        snippet = " ".join(hit.text.split())
        if len(snippet) > 320:
            snippet = snippet[:320] + "..."
        print(f"    {snippet}\n")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    settings = _settings(args)
    with Ingestor(settings) as ingestor:
        print(json.dumps(ingestor.stats(), indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    settings = _settings(args)
    app = create_app(settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    settings = _settings(args)
    results = run_benchmark(
        settings,
        docs=args.docs,
        seed=args.seed,
        regenerate=args.regenerate,
        k=args.k,
        output_dir=args.output,
    )
    print(render_markdown(results))
    print(f"Wrote {Path(args.output) / 'results.json'}")
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    settings = _settings(args)
    removed = settings.reset_index()
    if args.corpus and (settings.data_dir / "corpus").exists():
        shutil.rmtree(settings.data_dir / "corpus")
        removed += 1
    print(f"Reset complete ({removed} paths removed).")
    return 0


def _cmd_build_native(args: argparse.Namespace) -> int:
    from .build import build, verify

    build()
    print(verify())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docpipe",
        description="High-throughput document ingestion for AI.",
    )
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", parents=[common], help="Generate a reproducible synthetic corpus."
    )
    generate.add_argument("--docs", type=int, default=200)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--out", default=None)
    generate.add_argument("--formats", default="txt,pdf,html")
    generate.set_defaults(func=_cmd_generate)

    ingest = subparsers.add_parser(
        "ingest", parents=[common], help="Extract, chunk, embed and index files."
    )
    ingest.add_argument("paths", nargs="+")
    ingest.add_argument("--force", action="store_true")
    ingest.add_argument("--no-progress", action="store_true")
    ingest.set_defaults(func=_cmd_ingest)

    search = subparsers.add_parser(
        "search", parents=[common], help="Semantic search over the index."
    )
    search.add_argument("query", nargs="+")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--source-prefix", default=None)
    search.set_defaults(func=_cmd_search)

    stats = subparsers.add_parser(
        "stats", parents=[common], help="Show index statistics."
    )
    stats.set_defaults(func=_cmd_stats)

    serve = subparsers.add_parser(
        "serve", parents=[common], help="Start the web demo."
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_cmd_serve)

    bench = subparsers.add_parser(
        "bench", parents=[common], help="Run the end-to-end benchmark."
    )
    bench.add_argument("--docs", type=int, default=200)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--regenerate", action="store_true")
    bench.add_argument("-k", type=int, default=5)
    bench.add_argument("--output", default="bench")
    bench.set_defaults(func=_cmd_bench)

    reset = subparsers.add_parser(
        "reset", parents=[common], help="Delete the index (and optionally the corpus)."
    )
    reset.add_argument("--corpus", action="store_true")
    reset.set_defaults(func=_cmd_reset)

    build_native = subparsers.add_parser(
        "build-native", parents=[common], help="Compile the C++ chunker."
    )
    build_native.set_defaults(func=_cmd_build_native)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
