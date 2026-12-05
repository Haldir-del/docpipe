#!/usr/bin/env bash
# Prepare a Codespace / devcontainer for the demo:
# install dependencies, build the native chunker, and index a small corpus.
set -euo pipefail

pip install -e ".[dev,local-embeddings,upload]"

if ! command -v g++ >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y g++
fi

python -m docpipe build-native

# Small corpus so the first start is quick. The embedding model is cached in
# data/models and reused by later runs.
python -m docpipe generate --docs 50
python -m docpipe ingest data/corpus --no-progress

echo
echo "Ready. Start the demo with:"
echo "  python -m docpipe serve --host 0.0.0.0 --port 8000"
echo "Then open the forwarded port 8000."
