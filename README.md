[![CI](https://github.com/Haldir-del/docpipe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Haldir-del/docpipe/actions/workflows/ci.yml)
[![Docker](https://github.com/Haldir-del/docpipe/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/Haldir-del/docpipe/actions/workflows/docker.yml)

# docpipe

**High-throughput document ingestion for AI.**

Turn messy PDFs, HTML, DOCX, text and audio into clean, deduplicated, embedded chunks your LLM or RAG stack can actually use. Python for orchestration, C++ for the hot path, SQLite + numpy for a zero-infrastructure index, and a FastAPI demo UI.

```text
PDF / HTML / DOCX / TXT / audio
              │
              ▼
   ┌─────────────────────┐
   │ 1. Extract          │  PyMuPDF, HTML cleaner, faster-whisper
   │ 2. Clean            │  NFKC, control chars, de-hyphenation
   │ 3. Deduplicate      │  SHA-256 → SimHash → MinHash Jaccard
   │ 4. Chunk            │  boundary-aligned, overlapping, UTF-8 safe
   │ 5. Embed            │  static multilingual / transformer / OpenAI
   │ 6. Index            │  SQLite + float32 matrix + hybrid search
   └─────────────────────┘
              │
              ▼
        semantic search / RAG
```

---

## See it running

**Local (fastest):**

```bash
python -m docpipe serve
# open http://127.0.0.1:8000
```

If the index is empty, build it first with the quickstart below.

**In the browser (GitHub Codespaces):**

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Haldir-del/docpipe)

The devcontainer installs dependencies, compiles the C++ chunker and indexes a 50-document corpus automatically. Then run:

```bash
python -m docpipe serve --host 0.0.0.0 --port 8000
```

Open the forwarded port 8000. To share the demo with a client, set that port to **Public** in the Codespaces Ports panel while the Codespace is running.

---

## Why this exists

AI products do not fail because the model is bad. They fail because the data is a mess: scanned PDFs, duplicated files, broken encodings, 400-page manuals with no structure, and a vector index that silently contains the same document twelve times.

`docpipe` is a complete, reproducible ingestion pipeline that handles those problems explicitly:

- **Idempotent** — content hashes mean re-running ingestion never duplicates work.
- **Incremental** — only new or changed files are processed; changed sources replace their old version.
- **Deduplicated** — exact hashes, SimHash prefilter, and MinHash Jaccard confirmation.
- **Fast** — batched embeddings, threaded extraction, and a C++ chunker with verified parity.
- **Observable** — per-stage timings, throughput, failures, and a benchmark harness.
- **Pluggable** — swap the embedder or the vector store without touching the pipeline.

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -e ".[dev,local-embeddings,upload]"

# Optional but recommended: compile the C++ chunker (needs g++/clang++).
python -m docpipe build-native

# Generate a reproducible corpus: 200 unique docs + 10 near-duplicates.
python -m docpipe generate --docs 200

# Extract, clean, deduplicate, chunk, embed and index.
python -m docpipe ingest data/corpus

# Search.
python -m docpipe search "confidentiality clause and penalty for disclosure" -k 5

# Start the web demo.
python -m docpipe serve
# open http://127.0.0.1:8000
```

The default embedder is a **static multilingual model** (`minishlab/potion-multilingual-128M`, 256 dimensions, 512 MB download). It runs on CPU at hundreds of chunks per second and needs no API key. It is downloaded once into `data/models/`.

If you do not compile the C++ core, everything still works with the Python chunker. If you skip the `local-embeddings` extra, `auto` falls back to the dependency-free `tfidf` embedder, so the demo still runs fully offline.

### Docker

```bash
docker compose up --build
# open http://127.0.0.1:8000
```

The image compiles the C++ core in a builder stage. On first start it generates and indexes a 500-document demo corpus (override with `DOCPIPE_DEMO_DOCS`), downloading the embedding model once. The corpus, model cache and SQLite index live in the `docpipe-data` volume, so restarts are incremental and idempotent.

```bash
# Rebuild the index from scratch.
docker compose down -v && docker compose up --build
```

---

## Benchmark

Measured on an 8-vCPU Windows laptop, Python 3.12, no GPU. Reproduce with:

```bash
python -m docpipe bench --docs 2000 --regenerate
```

The corpus is synthetic but deliberately messy: 2,000 unique documents plus 100 near-duplicates, in PDF, HTML and TXT, across legal, medical, technical, finance, HR, support, real-estate and news domains.

### End-to-end ingestion

| Metric | Value |
| --- | --- |
| Files seen | 2,100 |
| Documents indexed | 2,000 |
| Near-duplicates removed | **100 / 100** |
| Failed | 0 |
| Chunks produced | 11,634 |
| Throughput | **26.9 docs/s**, 156.7 chunks/s |
| Wall time | 74.3 s |
| Extraction | 48.1 s |
| Embedding | 8.2 s |
| Storage | 4.3 s |
| Chunking | 0.3 s |

### Retrieval quality (k = 5, 15 labeled queries)

| Metric | Value |
| --- | --- |
| Precision@5 | 0.987 |
| Hit rate@5 | 1.000 |
| Precision@1 | 1.000 |
| MRR | 1.000 |

### Chunker: Python vs C++

7.65 MB of text, 600-character chunks, best of 3 runs:

| Implementation | Time | Throughput | Chunks |
| --- | --- | --- | --- |
| Python reference | 0.722 s | 10.6 MB/s | 15,680 |
| C++ core (ctypes) | 0.078 s | **97.5 MB/s** | 15,680 |
| Speedup | **9.2×** | | offsets match: `true` |

### Quality vs speed

| Embedder | Dim | Docs/s | Chunks/s | Precision@1 | MRR |
| --- | --- | --- | --- | --- | --- |
| `potion-multilingual-128M` (static, default) | 256 | 26.9 | 156.7 | 1.000 | 1.000 |
| `paraphrase-multilingual-MiniLM-L12-v2` (transformer) | 384 | 1.2 | 7.2 | 0.933 | 0.956 |

The important result is the **profile**: at 2,000 documents, PDF extraction is 65% of wall time, embeddings 11%, storage 6%, and chunking 0.4%. The C++ chunker is 9× faster, but optimizing it alone would not move the needle. The pipeline is structured so the real bottlenecks — parsing and embedding — can be scaled independently.

---

## How it works

### 1. Extraction

| Format | Adapter |
| --- | --- |
| PDF | PyMuPDF, repeated header/footer removal, scanned-PDF detection |
| HTML | BeautifulSoup when installed, regex fallback, strips nav/script/footer |
| DOCX | `python-docx`, paragraphs + tables |
| TXT / MD / CSV | encoding detection (UTF-8, UTF-16, Latin-1) |
| Audio | `faster-whisper` (optional) |

Scanned PDFs without a text layer fail loudly instead of silently indexing empty pages.

### 2. Cleaning

Unicode NFKC normalization, control-character removal, soft-hyphen removal, PDF line-break de-hyphenation (`confiden-\ntiality` → `confidentiality`), whitespace normalization and paragraph preservation.

### 3. Deduplication

Three stages, each cheaper than the next:

1. **SHA-256 content hash** — exact duplicates are skipped before extraction.
2. **64-bit SimHash** — cheap Hamming-distance prefilter over word unigrams + bigrams.
3. **MinHash Jaccard** — 64-hash signature confirms candidates, avoiding false positives on documents that merely share templates or boilerplate.

This matters: a SimHash-only threshold that catches the injected duplicates also removed 59 of 200 legitimate documents in an early run. The two-stage design caught 100/100 duplicates with zero false positives.

### 4. Chunking

Boundary-aligned, overlapping chunks with byte offsets, implemented twice:

- `docpipe/chunk.py` — readable Python reference.
- `cpp/chunker.cpp` — C++ core loaded via `ctypes` (no pybind11, no Python headers, no ABI headaches).

A randomized test asserts byte-for-byte parity across 1,200 inputs, including UTF-8 and edge-case overlaps. The default 600-character budget is a pragmatic fit for 128-token embedding models; lower it to ~480 for strict truncation-free encoding, or raise it for longer-context models.

### 5. Embeddings

| Backend | Use case |
| --- | --- |
| `fastembed` + `potion-multilingual-128M` | Default. CPU-only, multilingual, ~300 chunks/s. |
| `fastembed` + `paraphrase-multilingual-MiniLM-L12-v2` | Higher quality, ~7 chunks/s on CPU. |
| `fastembed` + `BAAI/bge-small-en-v1.5` | English, 384d. |
| `openai` + `text-embedding-3-small` | Managed API, batching + retries. |
| `tfidf` | Dependency-free lexical fallback for CI/offline. |

All vectors are L2-normalized before storage. The store records the embedding dimension and refuses to mix incompatible indexes.

### 6. Index and search

One SQLite file holds document metadata, chunk text, and float32 vectors. Search loads a contiguous matrix and uses BLAS for exact cosine similarity, then combines it with a lexical score:

```text
score = 0.65 × cosine(query, chunk) + 0.35 × lexical_overlap
```

Results are diversified with a per-document cap, so one long file cannot fill the entire top-k. The `VectorStore` class is the seam where you plug in pgvector, Qdrant or Milvus for larger corpora.

---

## Python + C++: where the split actually is

Python owns orchestration: connectors, extraction, dedup, batching, retries, storage and the API. C++ owns the byte-level hot loop: whitespace normalization, sentence-boundary detection, UTF-8-safe slicing and chunk offset generation.

The C++ core exposes a tiny C ABI:

```c
char* dp_normalize(const char* input);
int   dp_chunk(const char* text, int max_chars, int overlap,
               int* out_starts, int* out_ends, int capacity);
void  dp_free(void* pointer);
```

That avoids pybind11 and Python headers entirely. The DLL is statically linked against the MinGW runtime on Windows, so it loads with a plain `ctypes.CDLL`.

Build it with:

```bash
python -m docpipe build-native
# or
python scripts/build_cpp.py
```

If no compiler is available, `Chunker` falls back to Python automatically.

---

## Scaling to millions

The current implementation is intentionally dependency-free and exact. For larger deployments:

| Bottleneck | Scaling path |
| --- | --- |
| PDF parsing | Process pool or distributed workers; OCR workers for scans |
| Embeddings | GPU / ONNX batch server; async queue with backpressure |
| Vector search | pgvector, Qdrant or Milvus behind the `VectorStore` interface |
| Dedup | LSH banding on MinHash signatures instead of the current linear scan |
| Orchestration | SQS/Kafka/Redis queue, checkpoint per batch, dead-letter queue |
| Observability | Prometheus metrics per stage, per-tenant cost tracking |

The pipeline already provides the properties those systems need: content-hash idempotency, batched writes, bounded memory, and a single-writer consistency model.

---

## Configuration

Every setting is available as a CLI flag and a `DOCPIPE_*` environment variable.

| Setting | Default | Description |
| --- | --- | --- |
| `DOCPIPE_DATA_DIR` | `data` | Index, corpus, uploads and model cache |
| `DOCPIPE_EMBEDDER` | `auto` | `auto`, `tfidf`, `fastembed`, `openai` |
| `DOCPIPE_EMBED_MODEL` | `potion-multilingual-128M` | fastembed/OpenAI model name |
| `DOCPIPE_CHUNK_SIZE` | `600` | Target chunk size in characters |
| `DOCPIPE_CHUNK_OVERLAP` | `80` | Overlap between chunks |
| `DOCPIPE_WORKERS` | `4` | Extraction threads |
| `DOCPIPE_BATCH_SIZE` | `64` | Embedding batch size |
| `DOCPIPE_HYBRID_WEIGHT` | `0.35` | Lexical weight in hybrid search |
| `DOCPIPE_DEDUP_THRESHOLD` | `8` | SimHash Hamming prefilter |
| `DOCPIPE_DEDUP_JACCARD` | `0.65` | MinHash Jaccard confirmation |
| `DOCPIPE_MAX_PER_DOC` | `1` | Max chunks per document in results |
| `DOCPIPE_ONNX_THREADS` | all CPUs | ONNX Runtime threads |
| `DOCPIPE_NATIVE` | `1` | Use the C++ chunker when built |

Example:

```bash
DOCPIPE_EMBEDDER=openai \
DOCPIPE_EMBED_MODEL=text-embedding-3-small \
OPENAI_API_KEY=sk-... \
python -m docpipe ingest data/corpus
```

---

## HTTP API

```bash
python -m docpipe serve --host 0.0.0.0 --port 8000
```

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Demo UI |
| `GET` | `/api/health` | Embedder, dimension and chunker backend |
| `GET` | `/health` | Probe alias (same payload, hidden from the schema) |
| `GET` | `/api/stats` | Documents, chunks, index size |
| `POST` | `/api/search` | `{"query": "...", "k": 5}` |
| `POST` | `/api/ingest` | `{"path": "data/corpus", "force": false}` |
| `POST` | `/api/upload` | Multipart files, then ingest |
| `GET` | `/api/jobs/{id}` | Ingestion progress and result |

Example:

```bash
curl -s http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"invoice with VAT and due date","k":3}' | python -m json.tool
```

---

## Project layout

```text
docpipe/
  api.py          FastAPI app + demo UI
  bench.py        end-to-end benchmark harness
  build.py        native chunker build/verify
  chunk.py        Python reference chunker + native facade
  clean.py        cleaning, SimHash, MinHash, dedup
  cli.py          generate / ingest / search / serve / bench / reset
  config.py       settings and env overrides
  embed.py        tfidf, fastembed and OpenAI backends
  extract.py      PDF, HTML, DOCX, text and audio adapters
  models.py       Document, Chunk, SearchHit
  native.py       ctypes loader for the C++ core
  pipeline.py     ingestion orchestration and retrieval facade
  store.py        SQLite metadata + float32 vector index
  synth.py        reproducible corpus and retrieval evaluation
  static/         demo UI
cpp/
  chunker.cpp     C ABI chunker
scripts/
  build_cpp.py    build helper
tests/            21 tests: parity, dedup, store, pipeline, API
bench/
  results.json    generated benchmark evidence
  results.md
docker/
  entrypoint.sh   first-run corpus bootstrap
Dockerfile        multi-stage build (C++ core + slim runtime)
docker-compose.yml
```

---

## Testing

```bash
pytest -q
```

CI runs the same suite on Python 3.10–3.12 with the C++ core compiled, then ingests a small corpus end to end. A separate workflow builds the Docker image, starts the container, and verifies the native chunker, first-run ingestion and search over HTTP.

The suite covers:

- Python/C++ chunker parity on randomized UTF-8 inputs.
- Boundary snapping, overlap clamping and empty documents.
- Cleaning, hyphenation and repeated PDF header removal.
- SimHash + MinHash near-duplicate detection.
- Store search, source filters, per-document caps and dimension guards.
- Full ingest → search → re-ingest → near-duplicate → changed-source flow.
- API health, validation and empty-index behavior.

---

## Honest limitations

- **No built-in OCR yet.** Scanned PDFs are detected and rejected with a clear error; add PaddleOCR or Tesseract before ingestion.
- **Audio is optional.** It requires `faster-whisper` and a model download.
- **Dedup is linear in the number of indexed documents.** Fine for tens of thousands; use LSH banding for millions.
- **Exact search loads the vector matrix into RAM.** Fine up to ~100k chunks; use a vector database beyond that.
- **The benchmark corpus is synthetic.** It is reproducible and adversarial (near-duplicates, templates, multiple formats), but it is not a substitute for a real customer corpus.
- **Static embeddings trade quality for speed.** Use the transformer backend when retrieval quality matters more than throughput.

---

## Roadmap

- OCR adapter (Tesseract / PaddleOCR) with page-level confidence.
- Qdrant and pgvector adapters behind `VectorStore`.
- LSH banding for O(1)-ish dedup lookups.
- Token-aware chunking using the embedder's own tokenizer.
- Resumable batch checkpoints and a proper job queue.
- Prometheus metrics and per-stage tracing.
- Cross-encoder reranking.
- Table and image extraction.

---

## License

MIT. See [LICENSE](LICENSE).
