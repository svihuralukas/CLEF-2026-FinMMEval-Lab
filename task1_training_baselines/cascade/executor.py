"""Run model-written Python programs (program-of-thought) in separate processes with a time limit.

Each program runs in its own temporary directory with `python -I` (isolated mode: no user site,
no environment variables, no current directory on sys.path) and is killed after `timeout` seconds.
This is a guard against hangs and stray files, not a security sandbox - run it on a disposable
machine such as a Colab VM.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_program(code: str, timeout: float = 10.0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(path)], cwd=tmp, capture_output=True, text=True,
                               timeout=timeout, encoding="utf-8", errors="replace")
            return {"stdout": p.stdout[-2000:], "stderr": p.stderr[-1000:], "returncode": p.returncode,
                    "timeout": False}
        except subprocess.TimeoutExpired:
            return {"stdout": "", "stderr": "timeout", "returncode": None, "timeout": True}


def run_many(codes: list[str | None], timeout: float = 10.0, workers: int = 8) -> list[dict | None]:
    def one(code):
        return None if code is None else run_program(code, timeout)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, codes))
