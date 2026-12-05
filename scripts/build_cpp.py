"""Build the native C++ chunker.

Kept as a thin wrapper so the build logic is importable from the CLI
(``docpipe build-native``) and from Docker.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docpipe.build import build, verify  # noqa: E402

if __name__ == "__main__":
    build()
    print(verify())
