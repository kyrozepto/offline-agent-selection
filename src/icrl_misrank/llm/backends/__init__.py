"""Choice-scoring backends: ``hf`` (reference, training, mechanism), ``vllm`` (zoo throughput), ``fake`` (tests)."""
from __future__ import annotations

from .base import BackendStats, ChoiceBackend, ScoreResult


def make_backend(kind: str, model_id: str | None = None, **kwargs) -> ChoiceBackend:
    if kind == "fake":
        from .fake import FakeBackend

        return FakeBackend(**kwargs)
    if kind == "hf":
        from .hf import HFBackend

        return HFBackend(model_id, **kwargs)
    if kind == "vllm":
        from .vllm_backend import VLLMBackend

        return VLLMBackend(model_id, **kwargs)
    raise ValueError(f"unknown backend {kind!r} (hf | vllm | fake)")


__all__ = ["BackendStats", "ChoiceBackend", "ScoreResult", "make_backend"]
