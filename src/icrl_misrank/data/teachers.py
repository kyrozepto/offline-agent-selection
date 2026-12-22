"""Tabular learning histories for Algorithm Distillation / CV-ICRL on Dark Room.

The public CV-ICRL Dark Room pipeline collects learning histories from PPO
checkpoints. The outline allows "CPU-generated tabular learning traces when
compatible with the method", so we use a fixed mixture of tabular
Q-learners run on CPU (no GPU teacher cost). This is an altered teacher setup
and must not be called an exact reproduction of the published experiment.

Components
----------
q_eps         Q-learning, zero init, epsilon-greedy with per-episode decay
q_optimistic  Q-learning, optimistic init (systematic exploration), small epsilon

Teachers never see the goal: they learn only from observed rewards.
Time-limit ends of episodes are treated as non-terminal (bootstrap continues).
"""
from __future__ import annotations

import numpy as np

from ..envs.darkroom import N_ACTIONS, DarkroomTasks, index_state, transition_table
from .bandit_loggers import argmax_random_ties, categorical
from ..utils.seeding import stream_uniforms

TEACHERS = ("q_eps", "q_optimistic")


def _choice(values: list, u: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.minimum((u * len(arr)).astype(int), len(arr) - 1)]


def learning_histories(tasks: DarkroomTasks, n_episodes: int, teachers: dict,
                       chunk: int = 2048, stream_prefix: str = "") -> dict[str, np.ndarray]:
    fam = tasks.family
    N, S, A, H = len(tasks), fam.n_states, N_ACTIONS, fam.episode_len
    L = n_episodes * H
    T = transition_table(fam.size)
    weights = np.array([float((teachers.get(k) or {}).get("weight", 0.0)) for k in TEACHERS])
    weights = weights / weights.sum()
    p = stream_prefix

    out_s = np.zeros((N, L), dtype=np.int64)
    out_a = np.zeros((N, L), dtype=np.int8)
    out_r = np.zeros((N, L), dtype=np.int8)
    out_teacher = np.zeros(N, dtype=np.int8)
    ep_returns = np.zeros((N, n_episodes), dtype=np.float32)

    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        seeds = tasks.task_seeds[lo:hi]
        n = hi - lo
        rows = np.arange(n)
        goal = tasks.goal_idx[lo:hi]
        comp = categorical(np.broadcast_to(weights, (n, len(weights))),
                           stream_uniforms(seeds, p + "teacher/component", (1,))[:, 0])
        hp = stream_uniforms(seeds, p + "teacher/hparams", (4,))
        u = stream_uniforms(seeds, p + "teacher/u", (L, 3))

        cfg_e = teachers.get("q_eps") or {}
        cfg_o = teachers.get("q_optimistic") or {}
        is_opt = comp == 1
        alpha = np.where(is_opt, _choice(cfg_o.get("alpha", [0.5]), hp[:, 0]), _choice(cfg_e.get("alpha", [0.5]), hp[:, 0]))
        gamma = np.where(is_opt, float(cfg_o.get("gamma", 0.9)), float(cfg_e.get("gamma", 0.9)))
        q_init = np.where(is_opt, float(cfg_o.get("q_init", 1.0)), 0.0)
        decay = _choice(cfg_e.get("eps_decay", [0.85]), hp[:, 1])
        Q = np.repeat(q_init[:, None, None], S, axis=1).repeat(A, axis=2)

        for e in range(n_episodes):
            eps = np.where(
                is_opt,
                float(cfg_o.get("eps", 0.05)),
                np.maximum(float(cfg_e.get("eps_end", 0.05)), float(cfg_e.get("eps_start", 1.0)) * decay ** e),
            )
            s = np.full(n, fam.start_idx, dtype=np.int64)
            for h in range(H):
                t = e * H + h
                greedy = argmax_random_ties(Q[rows, s], u[:, t, 2])
                random_a = np.minimum((u[:, t, 1] * A).astype(int), A - 1)
                a = np.where(u[:, t, 0] < eps, random_a, greedy)
                s2 = T[s, a]
                r = (s2 == goal).astype(np.float64)
                target = r + gamma * Q[rows, s2].max(axis=1)
                Q[rows, s, a] += alpha * (target - Q[rows, s, a])
                out_s[lo:hi, t] = s
                out_a[lo:hi, t] = a
                out_r[lo:hi, t] = r
                ep_returns[lo:hi, e] += r
                s = s2
        out_teacher[lo:hi] = comp

    states = index_state(out_s, fam.size).astype(np.int8)
    return {"states": states, "actions": out_a, "rewards": out_r,
            "teacher": out_teacher, "episode_returns": ep_returns}
