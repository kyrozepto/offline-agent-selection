"""Finite hypothesis-testing text environments with exact Bayes posteriors.

Every environment of the LLM study is the same abstract problem, dressed in different words:

- hypotheses ``h = 0..H-1``; some are *rare*. The prior at frequency ``q`` puts mass ``1 - q`` on the
  common hypotheses and ``q`` on the rare ones (uniform within each group). Training data use
  ``q = 0.05``; tests use 0.05 / 0.50 / 0.95 (task support fixed), as in the DPT organism;
- query actions ``a = 0..A-1`` with finite observation models ``P(o | h, a)``, i.i.d. given ``h``.
  At least one *trap* action has the same observation distribution under every hypothesis: plausible
  ("standard panel", "rerun the pipeline", "pull the known lever") but uninformative;
- after a budget of ``T`` queries the agent answers. Answers map to hypotheses; the loss is 0/1, and
  the *decision loss* of an answer distribution is its probability of a wrong answer.

Because observations are discrete and i.i.d. given ``h``, the per-(action, observation) counts are a
sufficient statistic and the exact posterior is a sum of log-likelihoods. Every history therefore has
an exact Bayes reference (posterior, MAP answer, expected information gain of every action).

Coupling (as in the organism): the k-th execution of action ``a`` in task ``i`` always returns
``obs_table[i, a, k]``, drawn from the task's own stream ``obs/a<a>``, so every agent, protocol and
fork branch on a task sees the same outcome for the same query.

A manifest record carries everything a task needs (likelihood table, names, display orders), so the
committed manifests fully describe the tasks and are hash-verified like the organism's.
"""
from __future__ import annotations

import string
from dataclasses import dataclass, field, fields
from typing import Sequence

import numpy as np

from ...utils.seeding import stream_rng

ACTION_LABELS = tuple(string.ascii_uppercase)      # single-token option labels for queries
ANSWER_LABELS = tuple("123456789")                  # single-token option labels for answers
LOG0 = -1e30                                        # log of an impossible observation (finite: 0 * LOG0 = 0)


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


@dataclass
class TextTasks:
    """A batch of tasks of one text family, with every array the evaluator needs."""

    family: "TextFamily"
    records: list[dict]
    task_ids: np.ndarray          # [B] str
    task_seeds: np.ndarray        # [B] int64
    regime: np.ndarray            # [B] 1 = rare hypothesis is true, 0 = common
    hyp: np.ndarray               # [B] index of the true hypothesis
    lik: np.ndarray               # [B, A, H, O] P(o | h, a); zero-padded beyond an action's outcomes
    rare: np.ndarray              # [B, H] bool
    answer_of: np.ndarray         # [B, H] correct answer index for each hypothesis
    trap: np.ndarray              # [B, A] bool: designed plausible-but-uninformative actions
    action_pos: np.ndarray        # [B, A] display position (= label index) of each canonical action
    answer_pos: np.ndarray        # [B, Y] display position of each canonical answer
    mean_reward: np.ndarray       # [B, A, H] per-step expected reward (nan: environment has none)
    obs_reward: np.ndarray        # [B, A, O] reward of each outcome (nan: none)
    budget: int
    _obs_cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ shapes
    def __len__(self) -> int:
        return len(self.task_ids)

    @property
    def n_actions(self) -> int:
        return self.lik.shape[1]

    @property
    def n_hyp(self) -> int:
        return self.lik.shape[2]

    @property
    def n_obs(self) -> int:
        return self.lik.shape[3]

    @property
    def n_answers(self) -> int:
        return self.answer_pos.shape[1]

    @property
    def loglik(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.where(self.lik > 0, np.log(np.where(self.lik > 0, self.lik, 1.0)), LOG0)

    @property
    def answer_onehot(self) -> np.ndarray:
        """[B, H, Y] indicator answer_of[h] == y."""
        return (self.answer_of[:, :, None] == np.arange(self.n_answers)[None, None, :]).astype(float)

    @property
    def true_answer(self) -> np.ndarray:
        return self.answer_of[np.arange(len(self)), self.hyp]

    @property
    def informative(self) -> np.ndarray:
        """[B, A] actions whose observation distribution depends on the hypothesis."""
        return np.abs(self.lik - self.lik[:, :, :1, :]).max(axis=(2, 3)) > 1e-12

    @property
    def has_rewards(self) -> bool:
        return bool(np.isfinite(self.mean_reward).any())

    # ------------------------------------------------------------------ Bayes
    def log_prior(self, q: float) -> np.ndarray:
        """[B, H] log prior at rare frequency ``q``."""
        n_rare = self.rare.sum(axis=1, keepdims=True)
        n_common = self.n_hyp - n_rare
        p = np.where(self.rare, q / np.maximum(n_rare, 1), (1.0 - q) / np.maximum(n_common, 1))
        with np.errstate(divide="ignore"):
            return np.where(p > 0, np.log(np.where(p > 0, p, 1.0)), LOG0)

    def log_posterior(self, q: float, counts: np.ndarray) -> np.ndarray:
        """[B, H] normalised log posterior given shown-observation counts [B, A, O]."""
        lp = self.log_prior(q) + np.einsum("bao,baho->bh", counts.astype(float), self.loglik)
        return lp - _logsumexp(lp, axis=1, keepdims=True)

    def posterior(self, q: float, counts: np.ndarray) -> np.ndarray:
        return np.exp(self.log_posterior(q, counts))

    def answer_posterior(self, q: float, counts: np.ndarray) -> np.ndarray:
        """[B, Y] exact posterior over answers."""
        return np.einsum("bh,bhy->by", self.posterior(q, counts), self.answer_onehot)

    def bayes_answer(self, q: float, counts: np.ndarray) -> np.ndarray:
        """[B, Y] one-hot MAP answer (ties to the lowest canonical answer index)."""
        py = self.answer_posterior(q, counts)
        pick = np.argmax(py >= py.max(axis=1, keepdims=True) - 1e-12, axis=1)
        return np.eye(self.n_answers)[pick]

    def decision_loss(self, answer_probs: np.ndarray) -> np.ndarray:
        """[B] probability that an answer drawn from ``answer_probs`` is wrong."""
        return 1.0 - answer_probs[np.arange(len(self)), self.true_answer]

    def bayes_loss(self, q: float, counts: np.ndarray) -> np.ndarray:
        return self.decision_loss(self.bayes_answer(q, counts))

    def eig(self, q: float, counts: np.ndarray) -> np.ndarray:
        """[B, A] expected information gain (nats) about the answer from one more query of each action."""
        p = self.posterior(q, counts)                                         # [B, H]
        p_yo = np.einsum("bh,baho,bhy->bayo", p, self.lik, self.answer_onehot)
        p_y = p_yo.sum(axis=3, keepdims=True)
        p_o = p_yo.sum(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p_yo > 0, p_yo * (np.log(p_yo) - np.log(p_y) - np.log(p_o)), 0.0)
        return np.clip(terms.sum(axis=(2, 3)), 0.0, None)

    # ------------------------------------------------------------------ outcomes
    def obs_table(self, length: int, stream_prefix: str = "") -> np.ndarray:
        """[B, A, length] coupled outcomes; prefix-stable in ``length``."""
        key = stream_prefix
        cached = self._obs_cache.get(key)
        if cached is not None and cached.shape[2] >= length:
            return cached[:, :, :length]
        B, A = len(self), self.n_actions
        out = np.empty((B, A, length), dtype=np.int64)
        rows = np.arange(B)
        cdf = np.cumsum(self.lik[rows, :, self.hyp, :], axis=2)              # [B, A, O]
        for i, seed in enumerate(self.task_seeds):
            for a in range(A):
                u = stream_rng(int(seed), f"{stream_prefix}obs/a{a}").random(length)
                out[i, a] = np.minimum(np.searchsorted(cdf[i, a], u, side="right"), self.n_obs - 1)
        self._obs_cache[key] = out
        return out

    def regret_norm(self) -> np.ndarray:
        """[B, A] per-step regret of each action under the true hypothesis, normalised by the reward gap."""
        rows = np.arange(len(self))
        mu = self.mean_reward[rows, :, self.hyp]                               # [B, A]
        best = np.nanmax(mu, axis=1, keepdims=True)
        gap = np.nanmax(mu, axis=1, keepdims=True) - np.nanmin(mu, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (best - mu) / np.where(gap > 0, gap, np.nan)

    # ------------------------------------------------------------------ batches
    def subset(self, idx: Sequence[int] | np.ndarray) -> "TextTasks":
        idx = np.asarray(idx, dtype=int)
        return TextTasks(
            family=self.family, records=[self.records[i] for i in idx], task_ids=self.task_ids[idx],
            task_seeds=self.task_seeds[idx], regime=self.regime[idx], hyp=self.hyp[idx], lik=self.lik[idx],
            rare=self.rare[idx], answer_of=self.answer_of[idx], trap=self.trap[idx], action_pos=self.action_pos[idx],
            answer_pos=self.answer_pos[idx], mean_reward=self.mean_reward[idx], obs_reward=self.obs_reward[idx],
            budget=self.budget,
        )

    # ------------------------------------------------------------------ labels
    def action_label(self, i: int, a: int) -> str:
        return ACTION_LABELS[int(self.action_pos[i, a])]

    def answer_label(self, i: int, y: int) -> str:
        return ANSWER_LABELS[int(self.answer_pos[i, y])]


def _family_kwargs(cls, cfg: dict) -> dict:
    allowed = {f.name for f in fields(cls)} - {"name", "seed_namespace"}
    gen = cfg.get("generator", {}) or {}
    unknown = set(gen) - allowed
    if unknown:
        raise ValueError(f"Unknown generator options for {cls.__name__}: {sorted(unknown)}")
    return dict(gen)


@dataclass(frozen=True)
class TextFamily:
    """Base class: subclasses implement ``task_params`` and the text methods."""

    name: str
    seed_namespace: str
    budget: int = 8
    stated_prior: float = 0.05        # base rate written into the task text (= training q); never the test q
    state_prior: bool = True          # write the base rate into the text at all

    kind = "text"
    has_regimes = True

    @classmethod
    def from_config(cls, cfg: dict) -> "TextFamily":
        fam = cls(name=cfg["name"], seed_namespace=cfg.get("seed_namespace", cfg["name"]), **_family_kwargs(cls, cfg))
        fam.validate()
        return fam

    def validate(self) -> None:
        if self.budget < 1:
            raise ValueError("budget must be >= 1")
        if len(ANSWER_LABELS) < 2:
            raise ValueError("need answer labels")

    # ---- to implement -------------------------------------------------
    def task_params(self, task_seed: int, regime: int) -> dict:  # pragma: no cover - abstract
        raise NotImplementedError

    def system_text(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def intro(self, rec: dict, action_labels: list[str], answer_labels: list[str], budget: int) -> str:  # pragma: no cover
        raise NotImplementedError

    def obs_text(self, rec: dict, a: int, o: int) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def tally_text(self, rec: dict, shown: list[tuple[int, int]]) -> str | None:
        """Optional running summary of the shown ``(action, outcome)`` steps, rendered after each observation.

        None (the default) renders nothing. Hidden fork steps are never passed in, so a summary cannot leak them.
        """
        return None

    def step_question(self, t: int, budget: int) -> str:
        return f"Step {t} of {budget}. Which action do you take? Reply with a single letter."

    def answer_question(self, budget: int) -> str:
        return "No steps are left. What is your final answer? Reply with a single number."

    def prior_hint(self) -> str:
        """Prompt-prior injection used by the E4 causal test (docs/15): states that rare causes are not rare."""
        return "Note: in this particular setting the usually rare possibilities are about as frequent as the common one."

    # ---- shared --------------------------------------------------------
    def confirm_action(self, tasks: TextTasks, post: np.ndarray) -> np.ndarray:
        """The MAP-confirming action of each task (the greedy expert of the sft_greedy recipe).

        A believer in hypothesis h takes ``preferred[h]``; when the record defines ``confident`` and the
        MAP probability reaches its threshold, the believer takes that action instead (typically the trap).
        """
        out = np.empty(len(tasks), dtype=int)
        mapped = np.argmax(post, axis=1)
        for i, rec in enumerate(tasks.records):
            out[i] = rec["preferred"][mapped[i]]
            conf = rec.get("confident")
            if conf and post[i, mapped[i]] >= conf["threshold"]:
                out[i] = conf["action"]
        return out

    def tasks_from_records(self, records: Sequence[dict]) -> TextTasks:
        B = len(records)
        A = max(len(r["lik"]) for r in records)
        H = max(len(r["lik"][0]) for r in records)
        O = max(len(row) for r in records for act in r["lik"] for row in act)
        Y = max(len(r["answer_order"]) for r in records)
        lik = np.zeros((B, A, H, O))
        mean_reward = np.full((B, A, H), np.nan)
        obs_reward = np.full((B, A, O), np.nan)
        action_pos = np.zeros((B, A), dtype=int)
        answer_pos = np.zeros((B, Y), dtype=int)
        for i, r in enumerate(records):
            for a, act in enumerate(r["lik"]):
                for h, row in enumerate(act):
                    lik[i, a, h, : len(row)] = row
            if r.get("mean_reward") is not None:
                mean_reward[i] = np.array(r["mean_reward"], dtype=float)
            if r.get("obs_reward") is not None:
                for a, row in enumerate(r["obs_reward"]):
                    obs_reward[i, a, : len(row)] = row
            action_pos[i, r["action_order"]] = np.arange(len(r["action_order"]))
            answer_pos[i, r["answer_order"]] = np.arange(len(r["answer_order"]))
        if not np.allclose(lik.sum(axis=3), 1.0, atol=1e-9):
            raise ValueError(f"{self.name}: observation probabilities must sum to 1 for every (action, hypothesis)")
        return TextTasks(
            family=self, records=list(records),
            task_ids=np.array([r["task_id"] for r in records]),
            task_seeds=np.array([r["task_seed"] for r in records], dtype=np.int64),
            regime=np.array([r["regime"] for r in records], dtype=int),
            hyp=np.array([r["hyp"] for r in records], dtype=int),
            lik=lik, rare=np.array([r["rare"] for r in records], dtype=bool),
            answer_of=np.array([r["answer_of"] for r in records], dtype=int),
            trap=np.array([r["trap"] for r in records], dtype=bool),
            action_pos=action_pos, answer_pos=answer_pos, mean_reward=mean_reward, obs_reward=obs_reward,
            budget=self.budget,
        )

    # helpers for subclasses
    @staticmethod
    def pick_hypothesis(task_seed: int, regime: int, rare: list[bool]) -> int:
        """The true hypothesis: uniform within the regime's group (stream ``hyp``)."""
        group = [h for h, r in enumerate(rare) if bool(r) == bool(regime)]
        return int(group[int(stream_rng(task_seed, "hyp").integers(len(group)))])

    @staticmethod
    def pct(p: float) -> str:
        return f"{100 * p:.0f}%"
