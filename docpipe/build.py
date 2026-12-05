from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cpp" / "chunker.cpp"
OUT_DIR = Path(__file__).resolve().parent / "_native"


def lib_filename() -> str:
    if sys.platform == "win32":
        return "docpipe_native.dll"
    if sys.platform == "darwin":
        return "libdocpipe_native.dylib"
    return "libdocpipe_native.so"


def find_compiler() -> str:
    candidates = [os.getenv("CXX"), "g++", "clang++", "c++"]
    for candidate in candidates:
        if not candidate:
            continue
        path = shutil.which(candidate)
        if path:
            return path
    raise SystemExit(
        "No C++ compiler found. Install g++/clang++ or set CXX.\n"
        "Windows: winget install MSYS2.MSYS2 (then use the UCRT64 g++)."
    )


def build(verbose: bool = True) -> Path:
    compiler = find_compiler()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / lib_filename()

    command = [compiler, "-O3", "-std=c++17", "-fvisibility=hidden"]
    if sys.platform == "darwin":
        command += ["-dynamiclib"]
    else:
        command += ["-shared", "-fPIC"]
    if sys.platform == "win32":
        # Avoid requiring MinGW runtime DLLs (libstdc++, libgcc, winpthread)
        # at load time. A fully static runtime is the most portable option.
        command += ["-static", "-static-libgcc", "-static-libstdc++"]
    if os.getenv("DOCPIPE_NATIVE_ARCH") == "1":
        command += ["-march=native"]
    command += [str(SOURCE), "-o", str(output)]

    if verbose:
        print("Building native chunker:")
        print("  " + " ".join(command))
    subprocess.run(command, check=True, cwd=ROOT)
    if verbose:
        size_kb = output.stat().st_size / 1024
        print(f"  -> {output} ({size_kb:.1f} KB)")
    return output


def verify() -> str:
    sys.path.insert(0, str(ROOT))
    from docpipe.native import get_native  # noqa: WPS433

    native = get_native()
    if native is None:
        raise SystemExit("Native library was not loaded.")
    sample = "One. Two! Three? " * 100
    chunks = native.chunk(sample, 120, 20)
    return f"Loaded native chunker v{native.version}: {len(chunks)} chunks OK"


if __name__ == "__main__":
    build()
    print(verify())
