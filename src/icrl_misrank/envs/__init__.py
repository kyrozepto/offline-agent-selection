"""Task families.

``make_family(cfg)`` builds a family object from the ``family`` config section.
Families turn task seeds into task parameters and batches of tasks.
"""
from __future__ import annotations

from .bandit import AnchorBanditFamily, BanditFamily, BanditTasks
from .darkroom import DarkroomFamily, DarkroomTasks


def make_family(family_cfg: dict):
    kind = family_cfg["kind"]
    if kind == "bandit":
        return BanditFamily.from_config(family_cfg)
    if kind == "anchor_bandit":
        return AnchorBanditFamily.from_config(family_cfg)
    if kind in ("darkroom", "anchor_darkroom"):
        return DarkroomFamily.from_config(family_cfg)
    from ..llm.envs import TEXT_KINDS, make_text_family  # text families of the LLM study (docs/15)

    if kind in TEXT_KINDS:
        return make_text_family(family_cfg)
    raise ValueError(f"Unknown family kind {kind!r}")


__all__ = [
    "AnchorBanditFamily",
    "BanditFamily",
    "BanditTasks",
    "DarkroomFamily",
    "DarkroomTasks",
    "make_family",
]
