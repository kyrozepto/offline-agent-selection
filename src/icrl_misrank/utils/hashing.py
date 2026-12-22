"""SHA-256 helpers for manifests, datasets, configs and files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text_file(path: str | Path) -> str:
    """SHA-256 of a text file with CRLF normalised to LF.

    Manifests and the protocol file are committed with LF endings, but a Windows checkout
    with ``core.autocrlf=true`` writes CRLF. Hashing the normalised text keeps the recorded
    hashes (and locks) valid across platforms: a lock made on a laptop verifies on Colab.
    """
    with open(path, "rb") as f:
        return sha256_bytes(f.read().replace(b"\r\n", b"\n"))


def sha256_json(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_bytes(text.encode("utf-8"))


def sha256_arrays(arrays: Mapping[str, np.ndarray]) -> str:
    """Hash a dict of arrays, including names, dtypes and shapes.

    Arrays are hashed in a canonical (C-contiguous, little-endian) layout so
    the digest does not depend on memory order.
    """
    h = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        if arr.dtype.byteorder == ">":
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        h.update(name.encode())
        h.update(str(arr.dtype.str).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()
