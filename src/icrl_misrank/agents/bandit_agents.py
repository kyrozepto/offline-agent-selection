"""Bandit agents.

All agents are stateless functions of the *visible* history (actions and
rewards the agent retained), which makes forked protocol branches trivially
consistent. ``probs`` returns ``[B, K]`` action probabilities for the next
decision; ``t`` (the decision's time index used by UCB-style indices) is
``visible length + 1``.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import norm

from ..envs.bandit import CANDIDATE, SAFE, BanditTasks


def arm_stats(actions: np.ndarray, rewards: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-arm counts and reward sums ``[B, K]`` from a visible history."""
    B = actions.shape[0]
    counts = np.zeros((B, K))
    sums = np.zeros((B, K))
    if actions.shape[1] == 0:
        return counts, sums
    onehot = actions[:, :, None] == np.arange(K)[None, None, :]
    counts = onehot.sum(axis=1).astype(float)
    sums = (onehot * rewards[:, :, None]).sum(axis=1)
    return counts, sums


def argmax_probs(values: np.ndarray, tie_break: str = "split") -> np.ndarray:
    """One-hot argmax. Ties are split evenly by default (keeps probes unbiased under
    permutation); ``tie_break='first'`` gives the lowest index (Section 4 convention)."""
    mx = values.max(axis=1, keepdims=True)
    finite = np.isfinite(mx)
    tol = np.where(finite, 1e-12 * np.maximum(1.0, np.abs(np.where(finite, mx, 0.0))), 0.0)
    hit = values >= mx - tol
    if tie_break == "first":
        first = np.argmax(hit, axis=1)
        hit = np.zeros_like(hit)
        hit[np.arange(len(first)), first] = True
    return hit / hit.sum(axis=1, keepdims=True)


class BanditAgent(ABC):
    name = "agent"
    uses_hidden_info = False

    def reset(self, tasks: BanditTasks) -> None:
        self.tasks = tasks

    @abstractmethod
    def probs(self, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        ...


class UniformAgent(BanditAgent):
    name = "uniform"

    def probs(self, actions, rewards):
        B, K = len(self.tasks), self.tasks.n_arms
        return np.full((B, K), 1.0 / K)


class FixedRoleAgent(BanditAgent):
    """Always pull the arm with a given role (e.g. 'always safe', the training-prior greedy policy)."""

    def __init__(self, role: int = SAFE) -> None:
        self.role = role
        self.name = f"always_{['safe', 'candidate', 'distractor'][role]}"

    def probs(self, actions, rewards):
        B, K = len(self.tasks), self.tasks.n_arms
        out = np.zeros((B, K))
        out[np.arange(B), self.tasks.arm_with_role(self.role)] = 1.0
        return out


class EmpiricalMeanAgent(BanditAgent):
    """Greedy on empirical means, untried arms first (DPT's 'Emp' baseline, online variant)."""

    name = "emp_mean"

    def probs(self, actions, rewards):
        K = self.tasks.n_arms
        counts, sums = arm_stats(actions, rewards, K)
        values = np.where(counts > 0, sums / np.maximum(counts, 1), np.inf)
        return argmax_probs(values)


class UCBAgent(BanditAgent):
    """UCB1: mean + c * sigma * sqrt(2 log t / n), untried arms first. ``c`` tuned on validation."""

    def __init__(self, c: float = 1.0, scale_by_sigma: bool = True) -> None:
        self.c = c
        self.scale_by_sigma = scale_by_sigma
        self.name = f"ucb_c{c:g}"

    def probs(self, actions, rewards):
        K = self.tasks.n_arms
        counts, sums = arm_stats(actions, rewards, K)
        t = actions.shape[1] + 1
        scale = self.tasks.sigma if self.scale_by_sigma else 1.0
        bonus = self.c * scale * np.sqrt(2.0 * math.log(t) / np.maximum(counts, 1))
        values = np.where(counts > 0, sums / np.maximum(counts, 1) + bonus, np.inf)
        return argmax_probs(values)


class DPTAnchorUCBAgent(BanditAgent):
    """The public DPT repository's UCB baseline: mean + const / sqrt(max(1, n)), untried first."""

    def __init__(self, const: float = 1.0) -> None:
        self.const = const
        self.name = f"dpt_ucb{const:g}"

    def probs(self, actions, rewards):
        K = self.tasks.n_arms
        counts, sums = arm_stats(actions, rewards, K)
        values = sums / np.maximum(counts, 1) + self.const / np.maximum(1.0, np.sqrt(counts))
        values = np.where(counts > 0, values, np.inf)
        return argmax_probs(values)


def gaussian_posterior(prior_mean, prior_var, counts, sums, noise_var):
    """Conjugate Gaussian update: returns posterior mean and variance per arm."""
    post_var = 1.0 / (1.0 / prior_var + counts / noise_var)
    post_mean = post_var * (prior_mean / prior_var + sums / noise_var)
    return post_mean, post_var


def prob_max_gaussian(mean: np.ndarray, var: np.ndarray, n_mc: int = 4096, seed: int = 0) -> np.ndarray:
    """P(arm a has the largest draw) for independent Gaussians; exact for K = 2."""
    B, K = mean.shape
    if K == 2:
        p0 = norm.cdf((mean[:, 0] - mean[:, 1]) / np.sqrt(var[:, 0] + var[:, 1] + 1e-300))
        return np.stack([p0, 1.0 - p0], axis=1)
    rng = np.random.default_rng(seed)
    draws = mean[:, None, :] + np.sqrt(var)[:, None, :] * rng.standard_normal((B, n_mc, K))
    winners = draws.argmax(axis=2)
    return np.stack([(winners == a).mean(axis=1) for a in range(K)], axis=1)


class GaussianTSAgent(BanditAgent):
    """Thompson sampling with an independent N(prior_mean, prior_var) prior per arm.

    The broad-prior reference (prior_var tuned on validation) and DPT's anchor
    baseline (prior 0.5, 1/12) are both instances.
    """

    def __init__(self, prior_mean: float = 0.5, prior_var: float = 1.0, noise_var: float | None = None) -> None:
        self.prior_mean = prior_mean
        self.prior_var = prior_var
        self.noise_var = noise_var
        self.name = f"ts_v{prior_var:g}"

    def probs(self, actions, rewards):
        K = self.tasks.n_arms
        counts, sums = arm_stats(actions, rewards, K)
        nv = self.noise_var if self.noise_var is not None else self.tasks.sigma ** 2
        m, v = gaussian_posterior(self.prior_mean, self.prior_var, counts, sums, nv)
        return prob_max_gaussian(m, v)


class ExactPosteriorAgent(BanditAgent):
    """Exact two-regime posterior (structural reference; uses extra structural knowledge).

    Knows b, delta, sigma and that the candidate mean is b +/- delta. The
    posterior log-odds of the rare regime are
        log(q / (1 - q)) + sum_candidate 2 delta (r - b) / sigma^2
                         + sum_safe      2 eps   (r - b) / sigma^2   (informative control only).
    mode='ts': posterior sampling (what DPT approximates); mode='greedy': MAP decision.
    """

    uses_hidden_info = False  # uses the known task *structure*, never the task's regime

    def __init__(self, q_prior: float, delta: float, sigma: float, safe_shift: float = 0.0,
                 mode: str = "ts") -> None:
        self.q_prior = q_prior
        self.delta = delta
        self.sigma = sigma
        self.safe_shift = safe_shift
        self.mode = mode
        self.name = f"exact_{mode}_q{q_prior:g}"

    def posterior_rare(self, actions, rewards) -> np.ndarray:
        tasks = self.tasks
        cand = tasks.arm_with_role(CANDIDATE)
        safe = tasks.arm_with_role(SAFE)
        dev = rewards - tasks.b[:, None]
        llr = np.where(actions == cand[:, None], 2 * self.delta * dev / self.sigma ** 2, 0.0).sum(axis=1)
        if self.safe_shift > 0:
            llr += np.where(actions == safe[:, None], 2 * self.safe_shift * dev / self.sigma ** 2, 0.0).sum(axis=1)
        q = min(max(self.q_prior, 1e-12), 1 - 1e-12)
        return expit(math.log(q / (1 - q)) + llr)

    def probs(self, actions, rewards):
        tasks = self.tasks
        B, K = len(tasks), tasks.n_arms
        p_rare = self.posterior_rare(actions, rewards)
        if self.mode == "greedy":
            p_rare = (p_rare > 0.5).astype(float)
        out = np.zeros((B, K))
        rows = np.arange(B)
        out[rows, tasks.arm_with_role(CANDIDATE)] = p_rare
        out[rows, tasks.arm_with_role(SAFE)] = 1.0 - p_rare
        return out


def controller_tag(kappa: float | None = None, beta: float | None = None, v_min: float = 0.0,
                   widen_add: float = 0.0, initial_pulls: int = 0) -> str:
    """Agent-name suffix for non-default Gaussian-controller settings (empty for the default controller)."""
    parts = []
    if kappa is not None:
        parts.append(f"k{kappa:g}")
    if beta is not None:
        parts.append(f"b{beta:g}")
    if v_min:
        parts.append(f"vmin{v_min:g}")
    if widen_add:
        parts.append(f"wadd{widen_add:g}")
    if initial_pulls:
        parts.append(f"ip{int(initial_pulls)}")
    return "".join(f"_{p}" for p in parts)


class GaussianFusionAgent(BanditAgent):
    """Explicit learned-prior controller: Gaussian fusion of prior and evidence + an index.

    Prior per arm N(m0, v0) from the frozen prior network. With noise variance
    sigma^2 the prior pseudo-count is n0 = sigma^2 / v0 and after n pulls with
    reward sum S the posterior mean is (n0 m0 + S) / (n0 + n).

    index='ucb' (default): m_n + beta_t sqrt(sigma^2 / (n0 + n)) with the exploration schedule
        beta_t = sqrt(2 log t)       default (``kappa=None``): the controller of the outline's
                                     Section 4; reproduces its deterministic table exactly. In the
                                     SPICE workshop's notation (docs/10 [5], Def. 3.1) it is kappa = sqrt(2).
        beta_t = kappa sqrt(log t)   ``kappa``: the workshop's scheduled exploration. Its Cor. 3.4
                                     guarantees recovery from any fixed finite prior only for kappa > sqrt(6).
        beta_t = beta                ``beta``: constant optimism, as in the workshop's experiments
                                     (its Prop. 3.3: no fixed beta covers every prior).
    index='ts': Thompson sampling from the Gaussian posterior.

    Interventions (all leave the network weights and the history untouched):
    ``widen``          multiply v0 (H3 confidence manipulation; factors 1, 4, 16)
    ``v_min``          floor the network variance first, v0 = max(v0, v_min) (SPICE prior-variance floor)
    ``widen_add``      add w to v0 last (additive widening of Prior-Aligned Meta-RL, docs/10 [7])
    ``mean_override``  replace m0 (oracle-corrected mean diagnostic)
    ``initial_pulls``  pull every arm this many times first (Section 4 example uses 1)
    Effective prior variance: v0 = max(prior_var, v_min) * widen + widen_add.
    ``kappa``, ``beta``, ``v_min`` and ``widen_add`` are the probe's safeguards (tuned on validation
    only, eval/mechanism.py). This is a controlled reference algorithm, not a SPICE reproduction.
    """

    def __init__(self, prior_mean: np.ndarray, prior_var: np.ndarray, noise_var: float,
                 widen: float = 1.0, index: str = "ucb", initial_pulls: int = 0,
                 mean_override: np.ndarray | None = None, tie_break: str = "split",
                 name: str | None = None, kappa: float | None = None, beta: float | None = None,
                 v_min: float = 0.0, widen_add: float = 0.0) -> None:
        if kappa is not None and beta is not None:
            raise ValueError("Give either a growing schedule (kappa) or a constant one (beta), not both")
        if kappa is not None and kappa <= 0:
            raise ValueError("kappa must be positive")
        if beta is not None and beta < 0:
            raise ValueError("beta must be non-negative")
        if v_min < 0 or widen_add < 0:
            raise ValueError("v_min and widen_add must be non-negative")
        self.prior_mean = np.asarray(prior_mean, dtype=float)
        self.prior_var = np.asarray(prior_var, dtype=float)
        self.noise_var = float(noise_var)
        self.widen = float(widen)
        self.index = index
        self.initial_pulls = int(initial_pulls)
        self.mean_override = None if mean_override is None else np.asarray(mean_override, dtype=float)
        self.tie_break = tie_break
        self.kappa = None if kappa is None else float(kappa)
        self.beta = None if beta is None else float(beta)
        self.v_min = float(v_min)
        self.widen_add = float(widen_add)
        self.name = name or (f"gauss_{index}_w{widen:g}"
                             + controller_tag(self.kappa, self.beta, self.v_min, self.widen_add, self.initial_pulls))

    def reset(self, tasks: BanditTasks) -> None:
        super().reset(tasks)
        if self.prior_mean.shape != tasks.means.shape:
            raise ValueError("Prior arrays must be [B, K] for the tasks being evaluated")

    @property
    def m0(self) -> np.ndarray:
        return self.mean_override if self.mean_override is not None else self.prior_mean

    @property
    def v0(self) -> np.ndarray:
        return np.maximum(self.prior_var, self.v_min) * self.widen + self.widen_add

    @property
    def pseudo_counts(self) -> np.ndarray:
        return self.noise_var / self.v0

    def posterior(self, actions, rewards) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        K = self.tasks.n_arms
        counts, sums = arm_stats(actions, rewards, K)
        n0 = self.pseudo_counts
        mean = (n0 * self.m0 + sums) / (n0 + counts)
        return mean, n0 + counts, counts

    def bonus(self, t: int, eff: np.ndarray) -> np.ndarray:
        """Exploration bonus beta_t sqrt(sigma^2 / (n0 + n)) at decision index t."""
        if self.beta is not None:
            return self.beta * np.sqrt(self.noise_var / eff)
        c2 = 2.0 if self.kappa is None else self.kappa ** 2       # kappa=None: exactly sqrt(2 sigma^2 log t / eff)
        return np.sqrt(c2 * self.noise_var * math.log(t) / eff)

    def ucb_index(self, actions, rewards) -> np.ndarray:
        """``[B, K]`` posterior-UCB index m + beta_t sqrt(v) for the next decision."""
        mean, eff, _ = self.posterior(actions, rewards)
        return mean + self.bonus(actions.shape[1] + 1, eff)

    def probs(self, actions, rewards):
        B, K = len(self.tasks), self.tasks.n_arms
        L = actions.shape[1]
        if L < self.initial_pulls * K:
            out = np.zeros((B, K))
            out[:, L % K] = 1.0
            return out
        if self.index == "ucb":
            return argmax_probs(self.ucb_index(actions, rewards), self.tie_break)
        if self.index == "ts":
            mean, eff, _ = self.posterior(actions, rewards)
            return prob_max_gaussian(mean, self.noise_var / eff)
        raise ValueError(f"Unknown index {self.index!r}")


class DPTBanditAgent(BanditAgent):
    """A frozen DPT checkpoint acting with its native softmax sampling."""

    def __init__(self, model: torch.nn.Module, device: torch.device | str = "cpu",
                 temperature: float = 1.0, greedy: bool = False, max_batch: int = 1000,
                 name: str = "dpt") -> None:
        self.model = model.eval()
        self.device = torch.device(device)
        self.temperature = temperature
        self.greedy = greedy
        self.max_batch = max_batch
        self.name = name

    def reset(self, tasks: BanditTasks) -> None:
        super().reset(tasks)
        self._desc = torch.as_tensor(tasks.descriptor, dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def logits(self, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        K = self.tasks.n_arms
        B, L = actions.shape
        out = np.zeros((B, K))
        a_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        r_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        for lo in range(0, B, self.max_batch):
            hi = min(B, lo + self.max_batch)
            desc = self._desc[lo:hi]
            states = desc[:, None, :].expand(hi - lo, L, desc.shape[1])
            a1h = torch.nn.functional.one_hot(a_t[lo:hi], K).float()
            logits = self.model(desc, states, a1h, states, r_t[lo:hi])[:, -1, :]
            out[lo:hi] = logits.float().cpu().numpy()
        return out

    def probs(self, actions, rewards):
        logits = self.logits(actions, rewards)
        if self.greedy:
            return argmax_probs(logits)
        z = logits / self.temperature
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)
