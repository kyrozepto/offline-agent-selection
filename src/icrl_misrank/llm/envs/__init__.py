"""Text environments of the LLM study (Lean plan: bandit, clinic, fault localisation; + a held-out clinic variant).

``make_text_family(family_cfg)`` mirrors ``icrl_misrank.envs.make_family``; the organism's registry
dispatches the text kinds here, so manifests, hashing and locking are shared with the organism.
"""
from __future__ import annotations

from .bandit_text import TextBanditFamily
from .base import ACTION_LABELS, ANSWER_LABELS, TextFamily, TextTasks
from .clinic import ClinicFamily
from .faultloc import FaultLocFamily

TEXT_KINDS = {"text_bandit": TextBanditFamily, "clinic": ClinicFamily, "faultloc": FaultLocFamily}


def make_text_family(family_cfg: dict) -> TextFamily:
    kind = family_cfg["kind"]
    if kind not in TEXT_KINDS:
        raise ValueError(f"Unknown text family kind {kind!r}; have {sorted(TEXT_KINDS)}")
    return TEXT_KINDS[kind].from_config(family_cfg)


__all__ = ["ACTION_LABELS", "ANSWER_LABELS", "TEXT_KINDS", "ClinicFamily", "FaultLocFamily", "TextBanditFamily",
           "TextFamily", "TextTasks", "make_text_family"]
