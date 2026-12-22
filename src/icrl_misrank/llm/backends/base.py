"""Choice scoring: the model's distribution over a finite set of option labels.

Every decision of the LLM study (next action, final answer) is a multiple-choice question whose options
are single-token labels (``A``..``H`` for actions, ``1``..``9`` for answers). One forward pass gives the
next-token log-probabilities; restricting them to the labels and renormalising is exactly constrained
decoding, so the agent's policy is that distribution and no free generation is needed (the "score
actions by logprob" saving of docs/14). ``label_mass`` - the probability the unconstrained model puts on
the labels at all - is recorded as a format-adherence diagnostic.

Labels are decomposed in context (``tokens.split_label``): prompt + label tokenizes as
prompt + separator + [label id]. When every label of a prompt shares the separator - an empty one for
single-token labels, ``" "`` for digits under Qwen / Llama 3 / OLMo (``" 1"`` -> ``[" ", "1"]``) - the prompt
is scored as one sequence ``prompt + separator`` and

    log p(label | prompt) = log p(separator | prompt) + log p(label id | prompt + separator),

which is the exact sequence log-probability with one forward pass (and, under vLLM, prefix caching) instead
of one pass per label. The separator term is shared by all labels, so it cancels in the renormalised policy
and only enters ``label_mass``. Prompts whose labels do not decompose this way fall back to exact
per-label sequence scoring.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

# Label decompositions are cached per (label, prompt ending): tokenisation at the boundary depends only on the
# last few characters (the label-scoring prompts end in "Action:", "Final answer:" or a chat-template suffix).
BOUNDARY_CHARS = 16


@dataclass(frozen=True)
class ChoicePlan:
    """How one prompt's labels are scored: ``prompt + separator`` then the label ids at the next position."""
    separator: tuple[int, ...]
    label_ids: tuple[int, ...]


@dataclass
class ScoreResult:
    logprobs: np.ndarray          # [N, L] log-probabilities renormalised over each prompt's labels (-inf padding)
    label_mass: np.ndarray        # [N] unconstrained probability on the labels (nan if the backend cannot tell)


@dataclass
class BackendStats:
    calls: int = 0
    prompts: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"calls": self.calls, "prompts": self.prompts, "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens, "generated_tokens": self.generated_tokens, **self.extra}

    def snapshot(self) -> dict:
        return dict(self.as_dict())


class ChoiceBackend:
    """Interface. Subclasses implement ``_score`` (and ``generate`` for thinking budgets)."""

    name = "base"
    add_special_tokens = True

    def __init__(self) -> None:
        self.stats = BackendStats()
        self.tokenizer = None
        self._label_cache: dict[tuple[str, str], tuple[tuple[int, ...], int] | None] = {}
        self._warned: set = set()

    # ------------------------------------------------------------------ public
    def choice_logprobs(self, prompts: list[str], labels: list[list[str]]) -> ScoreResult:
        if len(prompts) != len(labels):
            raise ValueError("one label list per prompt")
        if not prompts:
            return ScoreResult(np.zeros((0, 0)), np.zeros(0))
        L = max(len(x) for x in labels)
        out = np.full((len(prompts), L), -np.inf)
        mass = np.full(len(prompts), np.nan)
        raw = self._score(prompts, labels)
        for i, (lp, m) in enumerate(raw):
            lp = np.asarray(lp, dtype=float)
            z = np.logaddexp.reduce(lp) if np.isfinite(lp).any() else 0.0
            out[i, : len(lp)] = lp - z
            mass[i] = m
        self.stats.calls += 1
        self.stats.prompts += len(prompts)
        return ScoreResult(out, mass)

    def generate(self, prompts: list[str], max_tokens: int, stop: list[str] | None = None,
                 temperature: float = 0.6, seed: int = 0) -> list[str]:  # pragma: no cover - optional
        raise NotImplementedError(f"{self.name} backend cannot generate (thinking budgets need hf or vllm)")

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------ helpers
    def encode(self, text: str) -> list[int]:
        from ..tokens import encode

        return encode(self.tokenizer, text, base_style=self.add_special_tokens)

    def label_split(self, prompt: str, label: str) -> tuple[tuple[int, ...], int] | None:
        """``(separator ids, label id)`` of ``label`` right after ``prompt`` (``tokens.split_label``), cached."""
        from ..tokens import split_label

        key = (label, prompt[-BOUNDARY_CHARS:])
        if key not in self._label_cache:
            self._label_cache[key] = split_label(self.encode(prompt), self.encode(prompt + label))
        return self._label_cache[key]

    def choice_plan(self, prompt: str, labels: list[str]) -> ChoicePlan | None:
        """The one-pass plan for a prompt, or None if its labels need exact per-label sequence scoring."""
        parts = [self.label_split(prompt, lab) for lab in labels]
        seps = {p[0] for p in parts if p is not None}
        ids = [p[1] for p in parts if p is not None]
        if all(p is not None for p in parts) and len(seps) == 1 and len(set(ids)) == len(ids):
            return ChoicePlan(seps.pop(), tuple(ids))
        key = ("plan", tuple(labels), prompt[-BOUNDARY_CHARS:])
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(f"labels {labels} after {prompt[-BOUNDARY_CHARS:]!r} do not share a separator; "
                          "scoring them as exact token sequences (one pass per label)")
        return None

    def _score(self, prompts: list[str], labels: list[list[str]]) -> list[tuple[list[float], float]]:
        raise NotImplementedError
