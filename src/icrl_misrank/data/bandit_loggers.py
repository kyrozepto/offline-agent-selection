"""Vectorised logging policies for bandit histories.

Pretraining histories come from a *fixed mixture* of uniform exploration and
simple learning policies (outline, Section 5). Every task draws its logger
component, hyper-parameters and random numbers from its own named streams, so
a task's history does not depend on which other tasks share the batch.

Components
----------
uniform     each arm with probability 1/K
dirichlet   DPT's native roll-in: probs = (1 - c) Dirichlet(1) + c onehot(random arm),
            c drawn from {0, 0.1, ..., 1}
eps_greedy  empirical means, untried arms first, epsilon from a list
ucb         empirical mean + c * sigma * sqrt(2 log t / n), untried arms first
thompson    Gaussian Thompson sampling with a broad N(prior_mean, prior_var) prior

None of the components knows the regime; the candidate arm is pulled as often as
the policy's own exploration dictates.
"""
from __future__ import annotations

import numpy as np

from ..envs.bandit import BanditTasks
from ..utils.seeding import stream_normals, stream_rng, stream_uniforms

COMPONENTS = ("uniform", "dirichlet", "eps_greedy", "ucb", "thompson")


def argmax_random_ties(values: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Row-wise argmax; ties (including several +inf) broken by the uniform ``u``."""
    mx = values.max(axis=1, keepdims=True)
    is_max = values >= mx
    n_max = is_max.sum(axis=1)
    k = np.minimum((u * n_max).astype(int), n_max - 1)
    rank = np.cumsum(is_max, axis=1) - 1
    return np.argmax(is_max & (rank == k[:, None]), axis=1)


def categorical(probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF sampling of one index per row."""
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0 + 1e-12
    return np.argmax(u[:, None] < cdf, axis=1)


def _normalised_weights(loggers: dict) -> np.ndarray:
    w = np.array([float((loggers.get(name) or {}).get("weight", 0.0)) for name in COMPONENTS])
    if w.sum() <= 0:
        raise ValueError("Logger mixture needs at least one positive weight")
    return w / w.sum()


def simulate_logger_mixture(tasks: BanditTasks, horizon: int, loggers: dict,
                            stream_prefix: str = "") -> dict[str, np.ndarray]:
    """Roll out one history of ``horizon`` pulls per task with the logger mixture.

    Returns ``actions [B, H]``, ``rewards [B, H]`` and ``component [B]``.
    Rewards come from ``tasks.reward_table(horizon, stream_prefix)``.
    """
    B, K = tasks.means.shape
    seeds = tasks.task_seeds
    weights = _normalised_weights(loggers)
    p = stream_prefix

    u_comp = stream_uniforms(seeds, p + "logger/component", (1,))[:, 0]
    comp = categorical(np.broadcast_to(weights, (B, len(weights))), u_comp)
    hp = stream_uniforms(seeds, p + "logger/hparams", (3,))
    u = stream_uniforms(seeds, p + "logger/u", (horizon, 3))
    z = stream_normals(seeds, p + "logger/z", (horizon, K))

    eps_list = np.array((loggers.get("eps_greedy") or {}).get("eps", [0.1]), dtype=float)
    c_list = np.array((loggers.get("ucb") or {}).get("c", [1.0]), dtype=float)
    eps = eps_list[np.minimum((hp[:, 0] * len(eps_list)).astype(int), len(eps_list) - 1)]
    c_ucb = c_list[np.minimum((hp[:, 1] * len(c_list)).astype(int), len(c_list) - 1)]
    ts_cfg = loggers.get("thompson") or {}
    m0 = float(ts_cfg.get("prior_mean", 0.5))
    v0 = float(ts_cfg.get("prior_var", 1.0))

    # DPT-native Dirichlet action distribution with a coverage spike.
    dir_probs = np.zeros((B, K))
    for i, seed in enumerate(seeds):
        rng = stream_rng(int(seed), p + "logger/dirichlet")
        cov = rng.choice(np.round(np.arange(11) / 10, 1))
        spike = np.zeros(K)
        spike[rng.integers(K)] = 1.0
        dir_probs[i] = (1 - cov) * rng.dirichlet(np.ones(K)) + cov * spike

    table = tasks.reward_table(horizon, stream_prefix)
    sigma2 = tasks.sigma ** 2
    counts = np.zeros((B, K))
    sums = np.zeros((B, K))
    actions = np.zeros((B, horizon), dtype=np.int64)
    rewards = np.zeros((B, horizon))
    rows = np.arange(B)

    for t in range(horizon):
        a = np.zeros(B, dtype=np.int64)
        u_explore, u_arm, u_tie = u[:, t, 0], u[:, t, 1], u[:, t, 2]
        random_arm = np.minimum((u_arm * K).astype(int), K - 1)

        m = comp == 0
        a[m] = random_arm[m]
        m = comp == 1
        if m.any():
            a[m] = categorical(dir_probs[m], u_arm[m])

        emp = np.where(counts > 0, sums / np.maximum(counts, 1), np.inf)
        m = comp == 2
        if m.any():
            greedy = argmax_random_ties(emp[m], u_tie[m])
            a[m] = np.where(u_explore[m] < eps[m], random_arm[m], greedy)
        m = comp == 3
        if m.any():
            bonus = c_ucb[m, None] * tasks.sigma * np.sqrt(2.0 * np.log(t + 1.0) / np.maximum(counts[m], 1))
            idx = np.where(counts[m] > 0, emp[m] + bonus, np.inf)
            a[m] = argmax_random_ties(idx, u_tie[m])
        m = comp == 4
        if m.any():
            post_var = 1.0 / (1.0 / v0 + counts[m] / sigma2)
            post_mean = post_var * (m0 / v0 + sums[m] / sigma2)
            a[m] = np.argmax(post_mean + np.sqrt(post_var) * z[m, t], axis=1)

        r = table[rows, a, counts[rows, a].astype(int)]
        counts[rows, a] += 1
        sums[rows, a] += r
        actions[:, t] = a
        rewards[:, t] = r

    return {"actions": actions, "rewards": rewards, "component": comp.astype(np.int8)}


def uniform_logger(tasks: BanditTasks, length: int, stream: str = "protocolB/logger") -> dict[str, np.ndarray]:
    """The agent-independent public logger for supplied-evidence protocols.

    Arms are drawn uniformly at random; rewards come from the task's coupled
    reward table, so the k-th logged pull of an arm sees the same reward as the
    agent's own k-th pull of that arm.
    """
    B, K = tasks.means.shape
    u = stream_uniforms(tasks.task_seeds, stream, (length,))
    actions = np.minimum((u * K).astype(int), K - 1)
    table = tasks.reward_table(length)
    counts = np.zeros((B, K), dtype=int)
    rewards = np.zeros((B, length))
    rows = np.arange(B)
    for t in range(length):
        a = actions[:, t]
        rewards[:, t] = table[rows, a, counts[rows, a]]
        counts[rows, a] += 1
    return {"actions": actions, "rewards": rewards}


def balanced_dose_history(tasks: BanditTasks, dose: int, composition: str = "balanced",
                          stream: str = "dose/order") -> dict[str, np.ndarray]:
    """A supplied history containing exactly ``dose`` candidate-arm observations.

    composition='balanced': ``dose`` pulls of every arm in random order.
    composition='candidate_only': only the ``dose`` candidate pulls.
    """
    B, K = tasks.means.shape
    cand = tasks.arm_with_role(1)
    if (cand < 0).any():
        raise ValueError("Dose histories need tasks with a candidate arm")
    if composition == "balanced":
        base = np.tile(np.arange(K), dose)
        actions = np.zeros((B, K * dose), dtype=int)
        for i, seed in enumerate(tasks.task_seeds):
            actions[i] = stream_rng(int(seed), f"{stream}/{dose}").permutation(base)
    elif composition == "candidate_only":
        actions = np.repeat(cand[:, None], dose, axis=1)
    else:
        raise ValueError(f"Unknown dose composition {composition!r}")
    L = actions.shape[1]
    table = tasks.reward_table(max(L, 1))
    counts = np.zeros((B, K), dtype=int)
    rewards = np.zeros((B, L))
    rows = np.arange(B)
    for t in range(L):
        a = actions[:, t]
        rewards[:, t] = table[rows, a, counts[rows, a]]
        counts[rows, a] += 1
    return {"actions": actions, "rewards": rewards}
