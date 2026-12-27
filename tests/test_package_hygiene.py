"""Standalone MIT hygiene audit: zero private-stack leaks, zero binary blobs, and isolated cold import."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys


PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_ROOT / "src"

# Built from fragments so this hygiene test file itself contains zero literal private substrings
_FORBIDDEN_FRAGMENTS: tuple[tuple[str, str], ...] = (
    ("Av", "ain"),
    ("monty", "3090"),
    ("Sym", "Byte"),
    ("Crystal", "SR"),
    ("crystal_", "brain"),
    ("Probe ", "20"),
    ("ramanujan-", "mining"),
    (r"Qwen3\.", "5"),
    ("Qwen3", "-"),
)

_FORBIDDEN_BINARY_SUFFIXES = {".so", ".dylib", ".dll", ".pyc", ".pyo", ".pt", ".pth", ".bin"}


def test_zero_private_stack_leaks_and_zero_checked_in_binaries() -> None:
    pattern = re.compile("|".join(a + b for a, b in _FORBIDDEN_FRAGMENTS), flags=re.IGNORECASE)
    scanned_files = 0
    leaks: list[str] = []
    binaries: list[str] = []

    for path in sorted(PKG_ROOT.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(PKG_ROOT)
        if any(part == "__pycache__" or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.suffix.lower() in _FORBIDDEN_BINARY_SUFFIXES:
            binaries.append(str(rel))
            continue
        text = path.read_text(encoding="utf-8")
        scanned_files += 1
        for line_no, line in enumerate(text.splitlines(), start=1):
            m = pattern.search(line)
            if m is not None:
                leaks.append(f"{rel}:{line_no}: matched {m.group(0)!r}")

    assert scanned_files >= 10
    assert binaries == [], f"Unexpected binary artifacts inside package tree: {binaries}"
    assert leaks == [], f"Private stack leaks detected: {leaks}"


def test_isolated_subprocess_import_zero_external_repo_or_eager_torch() -> None:
    private_pkg = "crystal_" + "brain"
    code = (
        "import sys, exact_partition_kv as epkv; "
        f"assert {private_pkg!r} not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert epkv.__version__ == '0.1.0'"
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(SRC_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20.0,
    )
    assert proc.returncode == 0, f"Isolated import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
