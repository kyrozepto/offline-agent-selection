"""Training loops (resumable, deterministic batch order, checkpoint schedule)."""
from .runner import run_training

__all__ = ["run_training"]
