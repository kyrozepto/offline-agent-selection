"""Batched bandit rollouts with forkable state.

One ``BanditState`` holds a batch of adaptation trials. ``BanditRunner.run``
advances it by some steps, either with the agent's own (native) actions or
with forced actions, and either retaining or dropping the resulting
observations from the agent's visible history. Forking is ``state.copy()``.

Coupling: the k-th pull of arm a in task i always returns
``reward_table[i, a, k]`` in every branch. Policy-sampling randomness comes
from a named per-task stream, distinct for every branch.

Recorded per step: action, reward, pseudo-regret (mu* - mu_a, true means),
and a *decision probe* - the expected normalised gap of the agent's action
distribution at that point, ``sum_a pi(a | h) (mu* - mu_a) / norm_gap``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..agents.bandit_agents import BanditAgent
from ..data.bandit_loggers import categorical
from ..envs.bandit import CANDIDATE, BanditTasks
from ..utils.seeding import stream_uniforms


@dataclass
class BanditState:
    t: int                      # environment steps taken
    pulls: np.ndarray           # [B, K] pull counters (index into the reward table)
    vis_actions: np.ndarray     # [B, T] visible-history buffer
    vis_rewards: np.ndarray     # [B, T]
    vis_len: int
    actions: np.ndarray         # [B, T] every environment action (retained or not)
    rewards: np.ndarray         # [B, T]
    regret: np.ndarray          # [B, T] per-step pseudo-regret
    probe: np.ndarray           # [B, T] decision probe before each step
    forced: np.ndarray          # [T] step was forced
    retained: np.ndarray        # [T] step entered the visible history
    probs0: np.ndarray          # [B, K] the agent's action distribution before its first decision

    @classmethod
    def start(cls, B: int, K: int, T: int) -> "BanditState":
        return cls(0, np.zeros((B, K), dtype=np.int64), np.zeros((B, T), dtype=np.int64), np.zeros((B, T)), 0,
                   np.full((B, T), -1, dtype=np.int64), np.zeros((B, T)), np.zeros((B, T)),
                   np.full((B, T), np.nan), np.zeros(T, dtype=bool), np.zeros(T, dtype=bool),
                   np.full((B, K), np.nan))

    def copy(self) -> "BanditState":
        return copy.deepcopy(self)

    def visible(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vis_actions[:, : self.vis_len], self.vis_rewards[:, : self.vis_len]


class BanditRunner:
    def __init__(self, tasks: BanditTasks, agent: BanditAgent, budget: int, table_len: int | None = None) -> None:
        self.tasks = tasks
        self.agent = agent
        self.budget = budget
        agent.reset(tasks)
        self.table = tasks.reward_table(table_len or budget)
        self.gaps = tasks.gaps
        self.norm = tasks.norm_gap
        self.rows = np.arange(len(tasks))

    def new_state(self) -> BanditState:
        return BanditState.start(len(self.tasks), self.tasks.n_arms, self.budget)

    def probe(self, probs: np.ndarray) -> np.ndarray:
        return (probs * self.gaps).sum(axis=1) / self.norm

    def decision_loss(self, state: BanditState) -> np.ndarray:
        """Normalised expected gap of the next action given the visible history (a probe)."""
        return self.probe(self.agent.probs(*state.visible()))

    def run(self, state: BanditState, n_steps: int, stream: str,
            forced: np.ndarray | None = None, retain: bool = True) -> BanditState:
        """Advance ``state`` in place by ``n_steps``.

        forced: optional ``[B, n_steps]`` arm indices (native actions if None).
        retain: whether observations enter the agent's visible history.
        """
        if state.t + n_steps > self.budget:
            raise ValueError("Exceeding the interaction budget")
        u = stream_uniforms(self.tasks.task_seeds, stream, (n_steps,))
        rows = self.rows
        for j in range(n_steps):
            t = state.t
            probs = self.agent.probs(*state.visible())
            if t == 0:
                state.probs0 = probs.copy()
            state.probe[:, t] = self.probe(probs)
            a = forced[:, j] if forced is not None else categorical(probs, u[:, j])
            k = state.pulls[rows, a]
            if k.max() >= self.table.shape[2]:
                raise ValueError("Reward table too short for this rollout")
            r = self.table[rows, a, k]
            state.pulls[rows, a] += 1
            state.actions[:, t], state.rewards[:, t] = a, r
            state.regret[:, t] = self.gaps[rows, a]
            state.forced[t] = forced is not None
            state.retained[t] = retain
            if retain:
                state.vis_actions[:, state.vis_len] = a
                state.vis_rewards[:, state.vis_len] = r
                state.vis_len += 1
            state.t += 1
        return state


def balanced_block(tasks: BanditTasks, n: int, stream: str) -> np.ndarray:
    """``[B, n]`` forced exploration actions: every arm equally often, random order."""
    K = tasks.n_arms
    if n % K:
        raise ValueError("Exploration block length must be a multiple of the number of arms")
    base = np.tile(np.arange(K), n // K)
    u = stream_uniforms(tasks.task_seeds, stream, (n,))
    order = np.argsort(u, axis=1)
    return base[order]


def redundant_block(tasks: BanditTasks, n: int) -> np.ndarray:
    """``[B, n]`` forced pulls of the safe arm: same length, no regime information."""
    safe = tasks.arm_with_role(0)
    return np.repeat(safe[:, None], n, axis=1)


def recovery_times(probe_curve: np.ndarray, threshold: float, consecutive: int) -> np.ndarray:
    """Interactions needed before ``consecutive`` successive probes are <= threshold.

    ``probe_curve[:, i]`` is the probe after ``i`` interactions (i = 0 .. T).
    Returns that ``i`` per task, or nan when it never happens (right-censored at T).
    """
    ok = probe_curve <= threshold
    B, T = ok.shape
    run = np.ones((B, T - consecutive + 1), dtype=bool)
    for c in range(consecutive):
        run &= ok[:, c: T - consecutive + 1 + c]
    hit = run.any(axis=1)
    first = np.argmax(run, axis=1).astype(float)
    return np.where(hit, first, np.nan)


def trial_metrics(runner: BanditRunner, state: BanditState, recovery_cfg: dict | None = None) -> dict[str, np.ndarray]:
    """Per-task outcomes of a finished (or partial) bandit trial."""
    tasks = runner.tasks
    T = state.t
    cand = tasks.arm_with_role(CANDIDATE)
    terminal = runner.decision_loss(state)
    acts = state.actions[:, :T]
    is_cand = acts == cand[:, None]
    first_cand = np.where(is_cand.any(axis=1), np.argmax(is_cand, axis=1) + 1.0, np.nan)
    vis_a, _ = state.visible()
    rows = runner.rows
    p0 = state.probs0
    entropy0 = -(np.where(p0 > 0, p0 * np.log(np.clip(p0, 1e-300, None)), 0.0)).sum(axis=1)
    out = {
        "cum_regret": state.regret[:, :T].sum(axis=1),
        "cum_regret_norm": state.regret[:, :T].sum(axis=1) / (T * runner.norm),
        "terminal_loss": terminal,
        "n_candidate_pulls": is_cand.sum(axis=1).astype(float),
        "n_candidate_obs": (vis_a == cand[:, None]).sum(axis=1).astype(float),
        "first_candidate_pull": first_cand,
        "candidate_pulls_first16": is_cand[:, :16].sum(axis=1).astype(float),
        # deployable behavioural predictors (no hidden information): the agent's own initial policy
        "p_candidate_t0": np.where(cand >= 0, p0[rows, np.maximum(cand, 0)], np.nan),
        "entropy_t0": entropy0,
    }
    if recovery_cfg:
        curve = np.concatenate([state.probe[:, :T], terminal[:, None]], axis=1)
        rt = recovery_times(curve, float(recovery_cfg["threshold"]), int(recovery_cfg["consecutive"]))
        out["recovery_time"] = rt
        out["recovered"] = (~np.isnan(rt)).astype(float)
    return out
