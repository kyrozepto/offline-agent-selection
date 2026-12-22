"""A deterministic stand-in model for tests and dry runs (no weights, no GPU).

Scores are a hash of (prompt, label) plus optional per-label biases, so the same prompt always gets the
same distribution and different histories get different ones. It exercises every code path of the
harness (rendering, batching, sampling, forks, tables) without a language model.
"""
from __future__ import annotations

import hashlib

from .base import ChoiceBackend


class _WhitespaceTokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token = "</s>"

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [hash(w) % 50000 for w in text.split()]}


class FakeBackend(ChoiceBackend):
    name = "fake"

    def __init__(self, seed: int = 0, bias: dict[str, float] | None = None, scale: float = 2.0, **_) -> None:
        super().__init__()
        self.seed, self.bias, self.scale = int(seed), dict(bias or {}), float(scale)
        self.tokenizer = _WhitespaceTokenizer()
        self.model_id = f"fake-{seed}"

    def _score(self, prompts, labels):
        out = []
        for p, labs in zip(prompts, labels):
            self.stats.prompt_tokens += len(p.split())
            scores = []
            for lab in labs:
                h = hashlib.sha256(f"{self.seed}|{p}|{lab}".encode()).digest()
                u = int.from_bytes(h[:8], "little") / 2**64
                scores.append(self.scale * (u - 0.5) + self.bias.get(lab.strip(), 0.0))
            out.append((scores, 1.0))
        return out

    def generate(self, prompts, max_tokens, stop=None, temperature=0.6, seed=0):
        return ["(no thoughts)" for _ in prompts]
