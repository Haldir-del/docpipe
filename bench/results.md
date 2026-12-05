# docpipe benchmark

Generated: 2026-12-05T22:48:17+00:00

## Configuration

| Setting | Value |
| --- | --- |
| Embedder | `fastembed:minishlab/potion-multilingual-128M` (dim 256) |
| Chunker | `native` |
| Chunk size / overlap | 600 / 80 chars |
| Workers / batch size | 4 / 64 |
| Corpus | 2100 files, 6.8 MB, formats html, pdf, txt |
| Near-duplicates injected | 100 |

## Ingestion

| Metric | Value |
| --- | --- |
| Documents indexed | 2000 |
| Skipped (already indexed) | 0 |
| Near-duplicates removed | 100 |
| Failed | 0 |
| Chunks produced | 11634 |
| Throughput | **26.93 docs/s**, 156.65 chunks/s, 0.087 MB/s |
| Wall time | 74.267 s |
| Embedding time | 8.223 s |
| Store time | 4.26 s |

## Retrieval quality (k=5)

| Metric | Value |
| --- | --- |
| Precision@5 | 0.987 |
| Hit rate@5 | 1.0 |
| Precision@1 | 1.0 |
| MRR | 1.0 |

## Chunker throughput (7.65 MB input, best of 3)

| Implementation | Time | Throughput | Chunks |
| --- | --- | --- | --- |
| Python | 0.7217 s | 10.59 MB/s | 15680 |
| C++ (ctypes) | 0.0784 s | 97.51 MB/s | 15680 |

C++ speedup: **9.2x**. Offsets match Python: `True`.
