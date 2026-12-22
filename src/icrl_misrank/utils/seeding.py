"""Deterministic, named random streams.

The outline asks for separate seeds for tasks, reward noise, action
permutations, logger behaviour, policy sampling and model initialisation.
We derive every stream from a *name* rather than from a counter, so that
adding a new stream never shifts an existing one:

    task_seed = seed_from_keys(family, split, index)        # published in manifests
    rng       = stream_rng(task_seed, "rewards")            # one stream per purpose

Names are hashed with SHA-256 into a ``numpy.random.SeedSequence``; PCG64
output is identical across platforms for a given numpy major version.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np

PROJECT_ENTROPY = "icrl-misrank/v1"


def _digest(*keys: object) -> bytes:
    text = "|".join(str(k) for k in (PROJECT_ENTROPY, *keys))
    return hashlib.sha256(text.encode("utf-8")).digest()


def seed_from_keys(*keys: object) -> int:
    """A 63-bit integer seed derived from arbitrary keys (stable, printable)."""
    return int.from_bytes(_digest(*keys)[:8], "little") & ((1 << 63) - 1)


def rng_from_keys(*keys: object) -> np.random.Generator:
    entropy = int.from_bytes(_digest(*keys)[:16], "little")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def stream_rng(task_seed: int, stream: str) -> np.random.Generator:
    """The generator for one purpose (``stream``) of one task."""
    return rng_from_keys("task", int(task_seed), stream)


def stream_uniforms(task_seeds: np.ndarray, stream: str, shape: tuple[int, ...]) -> np.ndarray:
    """Pre-draw uniforms of ``shape`` for every task from its own named stream.

    Vectorised simulators consume these arrays so that each task's randomness is
    independent of batch composition and ordering.
    """
    out = np.empty((len(task_seeds), *shape), dtype=np.float64)
    for i, seed in enumerate(task_seeds):
        out[i] = stream_rng(int(seed), stream).random(shape)
    return out


def stream_normals(task_seeds: np.ndarray, stream: str, shape: tuple[int, ...]) -> np.ndarray:
    out = np.empty((len(task_seeds), *shape), dtype=np.float64)
    for i, seed in enumerate(task_seeds):
        out[i] = stream_rng(int(seed), stream).standard_normal(shape)
    return out


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (CPU and CUDA) for a training run."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover - torch is a hard dependency
        pass
