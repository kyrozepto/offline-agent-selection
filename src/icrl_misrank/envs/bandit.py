"""Task family one: bandits with an uninformative safe arm.

A task has a *safe* arm with mean ``b`` and a *candidate* arm whose mean is
``b - delta`` in the common regime and ``b + delta`` in the rare regime.
Pulling the safe arm never reveals the regime; only candidate pulls do.

Observable to the agent (the "descriptor", used as the DPT state):
    [b, onehot(role of arm 0), ..., onehot(role of arm K-1)]
Hidden from the agent: the regime and the candidate mean.

Action indices are randomly permuted per task (and the role features with
them), so "arm 0" is never a shortcut for "safe".

Rewards are coupled across protocol branches with a pre-generated table:
the k-th pull of arm a in task i always returns ``table[i, a, k]``. Each
arm has its own named stream, so a longer table extends a shorter one.

Variants (all selected from config):
- ``informative_safe_shift = eps > 0`` - control where the safe arm *does*
  reveal the regime: safe mean ``b - eps`` (common) / ``b + eps`` (rare).
- ``n_arms = 4`` - two extra distractor arms with mean ``b - distractor_offset``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Sequence

import numpy as np

from ..utils.seeding import stream_rng

ROLE_NAMES = ("safe", "candidate", "distractor")
SAFE, CANDIDATE, DISTRACTOR = 0, 1, 2
N_ROLES = len(ROLE_NAMES)


@dataclass
class BanditTasks:
    """A batch of bandit tasks with everything the evaluator needs."""

    task_ids: np.ndarray        # [B] str
    task_seeds: np.ndarray      # [B] int64 (public)
    means: np.ndarray           # [B, K] true arm means (evaluator only)
    sigma: float                # reward noise std
    descriptor: np.ndarray      # [B, D] observable task features
    norm_gap: np.ndarray        # [B] normaliser for losses/regret (= delta in the main family)
    regime: np.ndarray          # [B] 1 = rare, 0 = common, -1 = not applicable
    b: np.ndarray               # [B] safe-arm mean (nan if not applicable)
    roles: np.ndarray           # [B, K] role id per arm (-1 if not applicable)
    _reward_cache: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.task_ids)

    @property
    def n_arms(self) -> int:
        return self.means.shape[1]

    @property
    def best_arm(self) -> np.ndarray:
        return np.argmax(self.means, axis=1)

    @property
    def mu_star(self) -> np.ndarray:
        return self.means.max(axis=1)

    @property
    def gaps(self) -> np.ndarray:
        """[B, K] per-arm suboptimality mu* - mu_a."""
        return self.mu_star[:, None] - self.means

    def arm_with_role(self, role: int) -> np.ndarray:
        """Index of the (first) arm with ``role`` in every task; -1 if absent."""
        hit = self.roles == role
        idx = np.argmax(hit, axis=1)
        return np.where(hit.any(axis=1), idx, -1)

    def reward_table(self, length: int, stream_prefix: str = "") -> np.ndarray:
        """[B, K, length] reward streams, prefix-stable in ``length``.

        The default prefix gives the *coupled* table shared by every protocol and
        branch on a task. Pretraining histories beyond the first use their own
        prefix (``hist1/`` ...), so no logged trajectory is ever reused.
        """
        cached = self._reward_cache.get(stream_prefix)
        if cached is not None and cached.shape[2] >= length:
            return cached[:, :, :length]
        B, K = self.means.shape
        z = np.empty((B, K, length))
        for i, seed in enumerate(self.task_seeds):
            for a in range(K):
                z[i, a] = stream_rng(int(seed), f"{stream_prefix}rewards/arm{a}").standard_normal(length)
        table = self.means[:, :, None] + self.sigma * z
        self._reward_cache[stream_prefix] = table
        return table

    def subset(self, idx: Sequence[int] | np.ndarray) -> "BanditTasks":
        idx = np.asarray(idx)
        return BanditTasks(
            task_ids=self.task_ids[idx], task_seeds=self.task_seeds[idx], means=self.means[idx],
            sigma=self.sigma, descriptor=self.descriptor[idx], norm_gap=self.norm_gap[idx],
            regime=self.regime[idx], b=self.b[idx], roles=self.roles[idx],
        )


def _family_kwargs(cls, cfg: dict) -> dict:
    allowed = {f.name for f in fields(cls)} - {"name", "seed_namespace"}
    gen = cfg.get("generator", {}) or {}
    unknown = set(gen) - allowed
    if unknown:
        raise ValueError(f"Unknown generator options for {cls.__name__}: {sorted(unknown)}")
    return {k: gen[k] for k in gen}


@dataclass(frozen=True)
class BanditFamily:
    name: str
    seed_namespace: str
    n_arms: int = 2
    delta: float = 0.20
    sigma: float = 0.20
    b_low: float = 0.35
    b_high: float = 0.65
    permute_actions: bool = True
    informative_safe_shift: float = 0.0
    distractor_offset: float = 0.40

    kind = "bandit"
    has_regimes = True

    @classmethod
    def from_config(cls, cfg: dict) -> "BanditFamily":
        fam = cls(name=cfg["name"], seed_namespace=cfg.get("seed_namespace", cfg["name"]),
                  **_family_kwargs(cls, cfg))
        if fam.n_arms < 2:
            raise ValueError("Need at least a safe and a candidate arm")
        if not 0 <= fam.informative_safe_shift < fam.delta:
            raise ValueError("informative_safe_shift must lie in [0, delta) to keep the optimal arm structure")
        return fam

    @property
    def state_dim(self) -> int:
        return 1 + N_ROLES * self.n_arms

    @property
    def action_dim(self) -> int:
        return self.n_arms

    def role_slots(self) -> list[int]:
        return [SAFE, CANDIDATE] + [DISTRACTOR] * (self.n_arms - 2)

    def task_params(self, task_seed: int, regime: int) -> dict:
        """Deterministic task parameters from a public seed and an assigned regime."""
        b = float(stream_rng(task_seed, "params").uniform(self.b_low, self.b_high))
        slots = self.role_slots()
        perm = (stream_rng(task_seed, "perm").permutation(self.n_arms)
                if self.permute_actions else np.arange(self.n_arms))
        sign = 1.0 if regime == 1 else -1.0
        means = np.zeros(self.n_arms)
        roles = np.zeros(self.n_arms, dtype=int)
        for slot, role in enumerate(slots):
            if role == SAFE:
                value = b + sign * self.informative_safe_shift
            elif role == CANDIDATE:
                value = b + sign * self.delta
            else:
                value = b - self.distractor_offset
            means[perm[slot]] = value
            roles[perm[slot]] = role
        return {"b": b, "regime": int(regime), "perm": perm.tolist(),
                "means": means.round(12).tolist(), "roles": roles.tolist()}

    def descriptor(self, b: np.ndarray, roles: np.ndarray) -> np.ndarray:
        B, K = roles.shape
        onehot = np.zeros((B, K, N_ROLES), dtype=np.float32)
        onehot[np.arange(B)[:, None], np.arange(K)[None, :], roles] = 1.0
        return np.concatenate([b[:, None].astype(np.float32), onehot.reshape(B, K * N_ROLES)], axis=1)

    def tasks_from_records(self, records: Sequence[dict]) -> BanditTasks:
        means = np.array([r["means"] for r in records], dtype=np.float64)
        roles = np.array([r["roles"] for r in records], dtype=int)
        b = np.array([r["b"] for r in records], dtype=np.float64)
        safe_idx = np.argmax(roles == SAFE, axis=1)
        cand_idx = np.argmax(roles == CANDIDATE, axis=1)
        rows = np.arange(len(records))
        return BanditTasks(
            task_ids=np.array([r["task_id"] for r in records]),
            task_seeds=np.array([r["task_seed"] for r in records], dtype=np.int64),
            means=means, sigma=self.sigma, descriptor=self.descriptor(b, roles),
            norm_gap=np.abs(means[rows, safe_idx] - means[rows, cand_idx]),
            regime=np.array([r["regime"] for r in records], dtype=int), b=b, roles=roles,
        )


@dataclass(frozen=True)
class AnchorBanditFamily:
    """The original DPT bandit generator (benchmark anchor).

    Means are i.i.d. U(0, 1); rewards are Gaussian with std ``noise_std``
    (the public code calls this ``--var`` but uses it as a standard deviation).
    The state is the constant ``[1]``. No regimes, no permutation.
    """

    name: str
    seed_namespace: str
    n_arms: int = 5
    noise_std: float = 0.3

    kind = "anchor_bandit"
    has_regimes = False
    state_dim = 1

    @classmethod
    def from_config(cls, cfg: dict) -> "AnchorBanditFamily":
        return cls(name=cfg["name"], seed_namespace=cfg.get("seed_namespace", cfg["name"]),
                   **_family_kwargs(cls, cfg))

    @property
    def action_dim(self) -> int:
        return self.n_arms

    @property
    def sigma(self) -> float:
        return self.noise_std

    def task_params(self, task_seed: int, regime: int | None = None) -> dict:
        means = stream_rng(task_seed, "params").uniform(0.0, 1.0, self.n_arms)
        return {"means": means.round(12).tolist(), "regime": -1}

    def tasks_from_records(self, records: Sequence[dict]) -> BanditTasks:
        B = len(records)
        means = np.array([r["means"] for r in records], dtype=np.float64)
        return BanditTasks(
            task_ids=np.array([r["task_id"] for r in records]),
            task_seeds=np.array([r["task_seed"] for r in records], dtype=np.int64),
            means=means, sigma=self.noise_std, descriptor=np.ones((B, 1), dtype=np.float32),
            norm_gap=np.ones(B), regime=-np.ones(B, dtype=int), b=np.full(B, np.nan),
            roles=-np.ones((B, self.n_arms), dtype=int),
        )
