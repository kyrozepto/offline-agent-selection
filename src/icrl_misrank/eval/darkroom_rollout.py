"""Batched Dark Room rollouts with forkable state.

An adaptation trial is a sequence of episodes from the fixed start cell.
Each episode has a *mode*:

- ``native``  the frozen agent acts (actions sampled from its probabilities);
- ``search``  the public systematic-search logger (tour of every candidate goal
  cell; stays on the goal once its reward is observed, if ``stop_at_goal``);
- ``stay``    redundant block: the agent stays at the start (no goal information);
- ``oracle``  straight to the true goal (upper-bound logger only);
- ``replay``  open-loop actions from ``runner.replay_actions`` [B, E, H] (other public loggers).

and a *retain* flag. Transitions are visible to the agent while the episode
runs; with ``retain=False`` they are removed from its context when the
episode ends (the evidence "was collected but not kept").

Fresh-start continuations (decision probes) run one extra episode from the
start without retaining it. For agents that are Markov within an episode
(DPT) the expected return is computed exactly by dynamic programming;
otherwise it is averaged over Monte Carlo passes with distinct streams.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..agents.darkroom_agents import DarkroomAgent, DarkroomHistory
from ..data.bandit_loggers import categorical
from ..data.darkroom_data import search_tour_table
from ..envs.darkroom import STAY, DarkroomTasks, markov_policy_value, opt_action, state_index
from ..utils.seeding import stream_uniforms

MODES = ("native", "search", "stay", "oracle", "replay")


@dataclass
class DarkroomState:
    episode: int
    t: int
    vis_states: np.ndarray       # [B, T, 2]
    vis_actions: np.ndarray      # [B, T]
    vis_next: np.ndarray         # [B, T, 2]
    vis_rewards: np.ndarray      # [B, T]
    vis_t: np.ndarray            # [T]
    vis_ep: np.ndarray           # [T]
    vis_len: int
    ep_returns: np.ndarray       # [B, E] environment return of every episode
    first_reward_step: np.ndarray  # [B] (nan = never rewarded)
    visited: np.ndarray          # [B, S] cells entered (environment level)
    ep_modes: list = field(default_factory=list)
    ep_retained: list = field(default_factory=list)

    @classmethod
    def start(cls, B: int, n_states: int, max_episodes: int, ep_len: int) -> "DarkroomState":
        T = max_episodes * ep_len
        return cls(0, 0, np.zeros((B, T, 2), dtype=np.int64), np.zeros((B, T), dtype=np.int64),
                   np.zeros((B, T, 2), dtype=np.int64), np.zeros((B, T)), np.zeros(T, dtype=np.int64),
                   np.zeros(T, dtype=np.int64), 0, np.zeros((B, max_episodes)), np.full(B, np.nan),
                   np.zeros((B, n_states), dtype=bool))

    def copy(self) -> "DarkroomState":
        return copy.deepcopy(self)

    def history(self) -> DarkroomHistory:
        n = self.vis_len
        return DarkroomHistory(self.vis_states[:, :n], self.vis_actions[:, :n], self.vis_next[:, :n],
                               self.vis_rewards[:, :n], self.vis_t[:n], self.vis_ep[:n])


class DarkroomRunner:
    def __init__(self, tasks: DarkroomTasks, agent: DarkroomAgent, n_episodes: int,
                 stop_at_goal: bool = True, extra_episodes: int = 1) -> None:
        self.tasks = tasks
        self.agent = agent
        self.fam = tasks.family
        self.n_episodes = n_episodes
        self.max_episodes = n_episodes + extra_episodes  # room for continuation forks
        self.stop_at_goal = stop_at_goal
        agent.reset(tasks)
        self.tour = search_tour_table(tasks)
        self.rows = np.arange(len(tasks))
        self.start_xy = np.array(self.fam.start_xy)
        self.replay_actions: np.ndarray | None = None

    def new_state(self) -> DarkroomState:
        return DarkroomState.start(len(self.tasks), self.fam.n_states, self.max_episodes, self.fam.episode_len)

    def run_episode(self, state: DarkroomState, mode: str, retain: bool, stream: str) -> DarkroomState:
        if mode not in MODES:
            raise ValueError(f"Unknown episode mode {mode!r}")
        if state.episode >= self.max_episodes:
            raise ValueError("No room left for another episode")
        B, H = len(self.tasks), self.fam.episode_len
        ep = state.episode
        if mode == "native":
            self.agent.begin_episode(state.history(), ep)
            u = stream_uniforms(self.tasks.task_seeds, f"{stream}/ep{ep}", (H,))
        pos = np.tile(self.start_xy, (B, 1))
        found = np.zeros(B, dtype=bool)
        start_len = state.vis_len
        for h in range(H):
            if mode == "native":
                a = categorical(self.agent.probs(pos, state.history(), h), u[:, h])
            elif mode == "search":
                a = np.where(found & self.stop_at_goal, STAY, self.tour[:, h])
            elif mode == "stay":
                a = np.full(B, STAY, dtype=np.int64)
            elif mode == "replay":
                a = self.replay_actions[:, ep, h].astype(np.int64)
            else:
                a = opt_action(pos, self.tasks.goals)
            nxt, r = self.tasks.step(pos, a)
            n = state.vis_len
            state.vis_states[:, n], state.vis_actions[:, n] = pos, a
            state.vis_next[:, n], state.vis_rewards[:, n] = nxt, r
            state.vis_t[n], state.vis_ep[n] = state.t, ep
            state.vis_len += 1
            state.ep_returns[:, ep] += r
            newly = (r > 0) & np.isnan(state.first_reward_step)
            state.first_reward_step[newly] = state.t
            state.visited[self.rows, state_index(nxt, self.fam.size)] = True
            found |= r > 0
            pos = nxt
            state.t += 1
        if not retain:
            state.vis_len = start_len
        state.ep_modes.append(mode)
        state.ep_retained.append(retain)
        state.episode += 1
        return state

    def run_plan(self, state: DarkroomState, plan: list[tuple[str, bool]], stream: str) -> DarkroomState:
        for mode, retain in plan:
            self.run_episode(state, mode, retain, stream)
        return state

    def continuation_value(self, state: DarkroomState, stream: str, n_samples: int = 8) -> np.ndarray:
        """Expected return of a fresh-start episode given the visible history (not retained)."""
        if self.agent.markov_within_episode:
            self.agent.begin_episode(state.history(), state.episode)
            return markov_policy_value(self.agent.policy_table(), self.tasks.goal_idx,
                                       self.fam.start_idx, self.fam.size, self.fam.episode_len)
        total = np.zeros(len(self.tasks))
        for j in range(n_samples):
            fork = state.copy()
            tag = f"{stream}/mc{j}"
            if hasattr(self.agent, "rng_tag"):
                self.agent.rng_tag = tag
            self.run_episode(fork, "native", retain=False, stream=tag)
            total += fork.ep_returns[:, state.episode]
        if hasattr(self.agent, "rng_tag"):
            self.agent.rng_tag = ""
        return total / n_samples

    def normalised_deficit(self, value: np.ndarray) -> np.ndarray:
        denom = self.tasks.oracle_return - self.tasks.random_return
        return (self.tasks.oracle_return - value) / np.where(denom > 0, denom, np.nan)


def trial_metrics(runner: DarkroomRunner, state: DarkroomState, terminal_value: np.ndarray,
                  n_episodes: int | None = None) -> dict[str, np.ndarray]:
    tasks, fam = runner.tasks, runner.fam
    E = n_episodes or state.episode
    H = fam.episode_len
    oracle, rand = tasks.oracle_return, tasks.random_return
    denom = np.where(oracle - rand > 0, oracle - rand, np.nan)
    rets = state.ep_returns[:, :E]
    total = rets.sum(axis=1)
    disc_ep = np.floor(state.first_reward_step / H)            # 0-based episode of first reward
    ep_idx = np.arange(E)[None, :]
    after = ep_idx > disc_ep[:, None]
    deficits = (oracle[:, None] - rets) / denom[:, None]
    n_after = after.sum(axis=1)
    post = np.where(n_after > 0, (deficits * after).sum(axis=1) / np.maximum(n_after, 1), np.nan)
    cand = np.array([state_index(np.array(c), fam.size) for c in fam.candidate_goals]) if not fam.anchor else None
    out = {
        "total_return": total,
        "norm_regret": (E * oracle - total) / (E * denom),
        "terminal_value": terminal_value,
        "terminal_loss": (oracle - terminal_value) / denom,
        "discovered": (~np.isnan(state.first_reward_step)).astype(float),
        "discovery_episode": disc_ep + 1,
        "post_discovery_deficit": post,
        "zero_denominator": (oracle - rand <= 0).astype(float),
    }
    if cand is not None:
        rare = np.array([state_index(np.array(c), fam.size) for c in fam.rare_goals])
        common = np.array([state_index(np.array(c), fam.size) for c in fam.common_goals])
        out["n_candidate_cells_visited"] = state.visited[:, cand].sum(axis=1).astype(float)
        out["visited_rare_side"] = state.visited[:, rare].any(axis=1).astype(float)
        out["visited_common_side"] = state.visited[:, common].any(axis=1).astype(float)
    return out
