"""Procedural names, so no task text can appear in any pretraining corpus.

Names are drawn from a task's own named random stream; the same seed always gives the same names.
"""
from __future__ import annotations

import numpy as np

_ONSETS = ["b", "br", "c", "d", "dr", "f", "g", "gr", "k", "kl", "l", "m", "n", "p", "pr", "r", "s", "st",
           "t", "tr", "v", "z"]
_VOWELS = ["a", "e", "i", "o", "u", "ae", "io", "ou"]
_CODAS = ["", "", "l", "n", "r", "s", "x", "th", "m"]
DISEASE_SUFFIX = ["fever", "syndrome", "disease", "palsy", "virus infection", "deficiency"]
VET_SUFFIX = ["mange", "rot", "fever", "wasting", "colic", "blight"]
STAGES = ["ingest", "decode", "validate", "deduplicate", "normalise", "enrich", "join", "aggregate",
          "rank", "compress", "encrypt", "export"]
COLOURS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "silver", "brown"]


def word(rng: np.random.Generator, syllables: int = 2) -> str:
    parts = [str(rng.choice(_ONSETS)) + str(rng.choice(_VOWELS)) for _ in range(syllables)]
    return ("".join(parts) + str(rng.choice(_CODAS))).capitalize()


def unique_words(rng: np.random.Generator, n: int, syllables: int = 2) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        w = word(rng, syllables)
        if w not in out:
            out.append(w)
    return out


def diseases(rng: np.random.Generator, n: int, theme: str = "human") -> list[str]:
    suffix = VET_SUFFIX if theme == "veterinary" else DISEASE_SUFFIX
    return [f"{w} {rng.choice(suffix)}" for w in unique_words(rng, n)]


def stages(rng: np.random.Generator, n: int) -> list[str]:
    return [str(s) for s in rng.choice(STAGES, size=n, replace=False)]


def colours(rng: np.random.Generator, n: int) -> list[str]:
    return [str(c) for c in rng.choice(COLOURS, size=n, replace=False)]
