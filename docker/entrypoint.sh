#!/bin/sh
# First-run bootstrap: generate and index the demo corpus so the UI is not
# empty. Subsequent starts reuse the persisted SQLite index in /data.
set -eu

DATA_DIR="${DOCPIPE_DATA_DIR:-/data}"
CORPUS_DIR="$DATA_DIR/corpus"
INDEX="$DATA_DIR/docpipe.db"

if [ ! -f "$INDEX" ]; then
    DOCS="${DOCPIPE_DEMO_DOCS:-500}"
    echo "First run: generating a ${DOCS}-document demo corpus in ${CORPUS_DIR}"
    python -m docpipe generate --docs "$DOCS"
    echo "Indexing demo corpus. The embedding model is downloaded once on first run."
    python -m docpipe ingest "$CORPUS_DIR" --no-progress
fi

exec "$@"
