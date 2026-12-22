"""GPU-time ledger and final-test access ledger.

The outline requires "a GPU-time ledger that includes every run, including
discarded ones". Each job wraps its work in :class:`GpuLedger`, which appends
a ``start`` and an ``end`` record (with status) to
``<run_root>/ledger/gpu_time.jsonl``. The queue runner additionally records
whole *sessions*, because Colab/Kaggle quotas are charged per session hour,
not per process.

The test-access ledger records every evaluation on a locked final-test split,
so repeated peeking is visible in the release package.
"""
from __future__ import annotations

import os
import socket
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .io import append_jsonl, read_jsonl
from .platform import detect_platform, gpu_info


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ledger_dir(run_root: str | Path) -> Path:
    path = Path(run_root) / "ledger"
    path.mkdir(parents=True, exist_ok=True)
    return path


class GpuLedger:
    """Context manager that records wall time and outcome of one job."""

    def __init__(self, run_root: str | Path, job: str, run_name: str, kind: str = "job",
                 cfg_hash: str = "", extra: dict | None = None) -> None:
        self.path = ledger_dir(run_root) / "gpu_time.jsonl"
        info = gpu_info()
        self.base = {
            "entry_id": uuid.uuid4().hex[:12],
            "kind": kind,
            "job": job,
            "run_name": run_name,
            "cfg_hash": cfg_hash,
            "platform": detect_platform(),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "gpu": (info.get("gpu_names") or ["cpu"])[0],
            "gpu_count_visible": info.get("gpu_count", 0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            **(extra or {}),
        }
        self.t0 = 0.0
        self.outcome: str | None = None      # set by the caller to report a failure that raised no exception

    def __enter__(self) -> "GpuLedger":
        self.t0 = time.time()
        append_jsonl({**self.base, "event": "start", "time": _now()}, self.path)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        hours = (time.time() - self.t0) / 3600.0
        status = self.outcome or "completed"
        if exc_type is KeyboardInterrupt:
            status = "interrupted"
        elif exc_type is not None:
            status = "failed"
        append_jsonl(
            {
                **self.base,
                "event": "end",
                "time": _now(),
                "status": status,
                "wall_hours": round(hours, 5),
                "error": "".join(traceback.format_exception_only(exc_type, exc)).strip() if exc else "",
            },
            self.path,
        )
        return False  # never swallow exceptions


def summarize_gpu_ledger(run_root: str | Path) -> pd.DataFrame:
    rows = [r for r in read_jsonl(ledger_dir(run_root) / "gpu_time.jsonl") if r.get("event") == "end"]
    if not rows:
        return pd.DataFrame(columns=["platform", "kind", "status", "n", "wall_hours"])
    df = pd.DataFrame(rows)
    return (
        df.groupby(["platform", "gpu", "kind", "status"], dropna=False)
        .agg(n=("entry_id", "count"), wall_hours=("wall_hours", "sum"))
        .reset_index()
        .sort_values(["platform", "kind", "status"])
    )


def record_test_access(run_root: str | Path, key: str, info: dict) -> int:
    """Append a final-test access record; return how many times ``key`` was accessed before."""
    path = ledger_dir(run_root) / "test_access.jsonl"
    previous = sum(1 for r in read_jsonl(path) if r.get("key") == key)
    append_jsonl({"time": _now(), "key": key, "previous_accesses": previous, **info}, path)
    return previous
