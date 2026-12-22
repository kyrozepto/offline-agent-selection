"""Dark Room agents.

Interface: ``reset(tasks)``, ``begin_episode(hist)`` at every episode start,
``probs(obs, hist, ep_step) -> [B, 5]`` at every step. ``hist`` holds the
transitions the agent *retained* so far (forked branches may drop some).

Agents whose policy is Markov within an episode (DPT keeps its context fixed
until the episode ends) also expose ``policy_table()`` ``[B, S, 5]``; the
evaluator then computes continuation returns exactly by dynamic programming.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

from ..envs.darkroom import N_ACTIONS, STAY, DarkroomTasks, all_states, opt_action, state_index
from ..utils.seeding import rng_from_keys
from ..data.darkroom_data import search_tour_table


@dataclass
class DarkroomHistory:
    states: np.ndarray        # [B, L, 2]
    actions: np.ndarray       # [B, L]
    next_states: np.ndarray   # [B, L, 2]
    rewards: np.ndarray       # [B, L]
    t_index: np.ndarray       # [L] environment step of each retained transition
    episode: np.ndarray       # [L] episode number of each retained transition

    @property
    def length(self) -> int:
        return self.actions.shape[1]

    @staticmethod
    def empty(B: int) -> "DarkroomHistory":
        return DarkroomHistory(np.zeros((B, 0, 2), dtype=np.int64), np.zeros((B, 0), dtype=np.int64),
                               np.zeros((B, 0, 2), dtype=np.int64), np.zeros((B, 0)),
                               np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))


def known_goal(hist: DarkroomHistory) -> tuple[np.ndarray, np.ndarray]:
    """(found [B], goal [B, 2]) from rewarded transitions in the visible history."""
    B = hist.actions.shape[0]
    if hist.length == 0:
        return np.zeros(B, dtype=bool), np.zeros((B, 2), dtype=np.int64)
    hit = hist.rewards > 0
    found = hit.any(axis=1)
    last = hist.length - 1 - np.argmax(hit[:, ::-1], axis=1)
    goal = hist.next_states[np.arange(B), last]
    return found, goal


class DarkroomAgent(ABC):
    name = "agent"
    markov_within_episode = False
    uses_hidden_info = False

    def reset(self, tasks: DarkroomTasks) -> None:
        self.tasks = tasks

    def begin_episode(self, hist: DarkroomHistory, episode: int = 0) -> None:
        """Called before every episode; ``episode`` is the 0-based index in the trial."""

    @abstractmethod
    def probs(self, obs: np.ndarray, hist: DarkroomHistory, ep_step: int) -> np.ndarray:
        ...

    def policy_table(self) -> np.ndarray | None:
        return None


def onehot(actions: np.ndarray) -> np.ndarray:
    out = np.zeros((*actions.shape, N_ACTIONS))
    np.put_along_axis(out, actions[..., None], 1.0, axis=-1)
    return out


class RandomDarkroomAgent(DarkroomAgent):
    name = "random"
    markov_within_episode = True

    def begin_episode(self, hist, episode=0):
        B, S = len(self.tasks), self.tasks.family.n_states
        self._table = np.full((B, S, N_ACTIONS), 1.0 / N_ACTIONS)

    def probs(self, obs, hist, ep_step):
        return np.full((len(obs), N_ACTIONS), 1.0 / N_ACTIONS)

    def policy_table(self):
        return self._table


class OracleDarkroomAgent(DarkroomAgent):
    """Goes straight to the true goal (upper bound; uses hidden information)."""

    name = "oracle"
    markov_within_episode = True
    uses_hidden_info = True

    def begin_episode(self, hist, episode=0):
        S = all_states(self.tasks.family.size)
        acts = opt_action(S[None, :, :], self.tasks.goals[:, None, :])
        self._table = onehot(acts)

    def probs(self, obs, hist, ep_step):
        return onehot(opt_action(obs, self.tasks.goals))

    def policy_table(self):
        return self._table


class SystematicAgent(DarkroomAgent):
    """Systematic exploration then exploitation (public reference, no hidden goal access).

    Follows a tour of all candidate goal cells (the public support) until a
    reward is observed, then walks straight to the rewarded cell and stays.
    """

    name = "systematic"

    def reset(self, tasks):
        super().reset(tasks)
        self.tour = search_tour_table(tasks)

    def probs(self, obs, hist, ep_step):
        found, goal = known_goal(hist)
        tour_a = self.tour[:, min(ep_step, self.tour.shape[1] - 1)]
        acts = np.where(found, opt_action(obs, goal), tour_a)
        return onehot(acts)


class PSRLAgent(DarkroomAgent):
    """Posterior sampling over the candidate goals with an exact prior (structural reference).

    Prior: (1 - q) spread over common goals, q over rare goals. Visiting a cell
    without reward eliminates it; a reward identifies the goal. A target is
    sampled at each episode start and re-sampled when it is falsified.
    """

    def __init__(self, q_prior: float, seed_key: str = "psrl") -> None:
        self.q_prior = q_prior
        self.seed_key = seed_key
        self.name = f"psrl_q{q_prior:g}"
        self.rng_tag = ""  # set by the evaluator for Monte Carlo continuation passes

    def reset(self, tasks):
        super().reset(tasks)
        fam = tasks.family
        self.cands = np.array(fam.common_goals + fam.rare_goals)
        nc, nr = len(fam.common_goals), len(fam.rare_goals)
        q = self.q_prior
        self.prior = np.array([(1 - q) / nc] * nc + [q / nr] * nr)
        self.target = np.zeros((len(tasks), 2), dtype=np.int64)
        self._episode = 0
        self._draws = np.zeros(len(tasks), dtype=np.int64)

    def _posterior(self, hist):
        B = len(self.tasks)
        alive = np.ones((B, len(self.cands)), dtype=bool)
        if hist.length:
            visited0 = hist.next_states[:, :, None, :] == self.cands[None, None, :, :]
            visited0 = visited0.all(axis=3) & (hist.rewards[:, :, None] == 0)
            alive &= ~visited0.any(axis=1)
        found, goal = known_goal(hist)
        w = alive * self.prior[None, :]
        w[found] = 0.0
        for i in np.where(found)[0]:
            w[i, np.all(self.cands == goal[i], axis=1)] = 1.0
        w = np.where(w.sum(1, keepdims=True) > 0, w, self.prior[None, :])  # guard (cannot happen for valid tasks)
        return w / w.sum(axis=1, keepdims=True)

    def _sample(self, idx, post):
        # Stateless keyed draws: forks and continuations never perturb the main rollout.
        for i in idx:
            rng = rng_from_keys(self.seed_key, self.rng_tag, int(self.tasks.task_seeds[i]),
                                self._episode, int(self._draws[i]))
            self.target[i] = self.cands[rng.choice(len(self.cands), p=post[i])]
            self._draws[i] += 1

    def begin_episode(self, hist, episode=0):
        self._episode = episode
        self._draws[:] = 0
        self._sample(range(len(self.tasks)), self._posterior(hist))

    def probs(self, obs, hist, ep_step):
        post = self._posterior(hist)
        tgt_idx = np.argmax(np.all(self.cands[None, :, :] == self.target[:, None, :], axis=2), axis=1)
        dead = post[np.arange(len(post)), tgt_idx] == 0
        if dead.any():
            self._sample(np.where(dead)[0], post)
        return onehot(opt_action(obs, self.target))


class DPTDarkroomAgent(DarkroomAgent):
    """Frozen DPT checkpoint with the public online protocol.

    The context holds the transitions of completed episodes and is fixed for
    the whole episode; the query is the current state. The policy is therefore
    Markov within an episode, so we evaluate all states once per episode.
    """

    markov_within_episode = True

    def __init__(self, model: torch.nn.Module, device: torch.device | str = "cpu",
                 temperature: float = 1.0, max_sequences: int = 4096, name: str = "dpt") -> None:
        self.model = model.eval()
        self.device = torch.device(device)
        self.temperature = temperature
        self.max_sequences = max_sequences
        self.name = name

    def reset(self, tasks):
        super().reset(tasks)
        self._queries = torch.as_tensor(all_states(tasks.family.size), dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def compute_logits(self, hist: DarkroomHistory) -> np.ndarray:
        B, S = len(self.tasks), self.tasks.family.n_states
        # Sliding window over the most recent transitions when the history outgrows the
        # model's context (the public online evaluation also keeps a sliding window).
        keep = slice(max(0, hist.length - self.model.max_context), hist.length)
        st = torch.as_tensor(hist.states[:, keep], dtype=torch.float32, device=self.device)
        ac = torch.nn.functional.one_hot(torch.as_tensor(hist.actions[:, keep], dtype=torch.long, device=self.device),
                                         N_ACTIONS).float()
        ns = torch.as_tensor(hist.next_states[:, keep], dtype=torch.float32, device=self.device)
        rw = torch.as_tensor(hist.rewards[:, keep], dtype=torch.float32, device=self.device)
        out = np.zeros((B, S, N_ACTIONS))
        per = max(1, self.max_sequences // S)
        for lo in range(0, B, per):
            hi = min(B, lo + per)
            n = hi - lo

            def rep(x):
                return x[lo:hi, None].expand(n, S, *x.shape[1:]).reshape(n * S, *x.shape[1:])

            q = self._queries[None].expand(n, S, 2).reshape(n * S, 2)
            logits = self.model(q, rep(st), rep(ac), rep(ns), rep(rw))[:, -1, :]
            out[lo:hi] = logits.float().reshape(n, S, N_ACTIONS).cpu().numpy()
        return out

    def begin_episode(self, hist, episode=0):
        z = self.compute_logits(hist) / self.temperature
        z -= z.max(axis=2, keepdims=True)
        p = np.exp(z)
        self._table = p / p.sum(axis=2, keepdims=True)

    def probs(self, obs, hist, ep_step):
        return self._table[np.arange(len(obs)), state_index(obs, self.tasks.family.size)]

    def policy_table(self):
        return self._table
