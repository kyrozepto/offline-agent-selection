"""Dark Room histories: DPT pretraining roll-ins and the systematic-search logger."""
from __future__ import annotations

import numpy as np

from ..envs.darkroom import (
    N_ACTIONS,
    STAY,
    DarkroomTasks,
    index_state,
    opt_action,
    step_states,
)
from ..utils.seeding import stream_rng


def dpt_rollin(tasks: DarkroomTasks, context_len: int, n_queries: int = 1,
               rollin: str = "uniform", stream_prefix: str = "",
               teachers: dict | None = None) -> dict[str, np.ndarray]:
    """Pretraining data in DPT's format.

    rollin='uniform' (DPT native): each context transition starts from a
    uniformly random cell with a uniformly random action - a *set* of
    transitions, not trajectories.
    rollin='episodic_random' (documented deviation, off by default):
    uniform-random-action episodes from the start cell with resets.
    rollin='teacher' (H1 pretraining recipe): the first ``context_len / episode_len``
    episodes of the tabular Q-learning teachers (``teachers``, as for AD) from
    scratch - *adaptive* contexts whose actions depend on the rewards seen so far.

    Each context gets ``n_queries`` query states (uniform cells) labelled with
    the expert's optimal action for the task's goal.
    """
    fam = tasks.family
    N, S, H = len(tasks), fam.n_states, context_len
    p = stream_prefix
    s_idx = np.zeros((N, H), dtype=np.int64)
    a = np.zeros((N, H), dtype=np.int64)
    q_idx = np.zeros((N, n_queries), dtype=np.int64)
    for i, seed in enumerate(tasks.task_seeds):
        rng = stream_rng(int(seed), p + "rollin")
        s_idx[i] = rng.integers(S, size=H)
        a[i] = rng.integers(N_ACTIONS, size=H)
        q_idx[i] = stream_rng(int(seed), p + "query").integers(S, size=n_queries)

    if rollin == "uniform":
        states = index_state(s_idx, fam.size)
        next_states = step_states(states, a, fam.size)
    elif rollin == "episodic_random":
        states = np.zeros((N, H, 2), dtype=np.int64)
        next_states = np.zeros((N, H, 2), dtype=np.int64)
        pos = np.tile(np.array(fam.start_xy), (N, 1))
        for t in range(H):
            if t % fam.episode_len == 0:
                pos = np.tile(np.array(fam.start_xy), (N, 1))
            states[:, t] = pos
            pos = step_states(pos, a[:, t], fam.size)
            next_states[:, t] = pos
    elif rollin == "teacher":
        if not teachers:
            raise ValueError("rollin='teacher' needs the teacher mixture (family.data.ad.teachers)")
        if H % fam.episode_len:
            raise ValueError("context_len must be a whole number of episodes for rollin='teacher'")
        from .teachers import learning_histories

        hist = learning_histories(tasks, H // fam.episode_len, teachers, stream_prefix=p + "dpt/")
        states = hist["states"].astype(np.int64)
        a = hist["actions"].astype(np.int64)
        next_states = step_states(states, a, fam.size)
    else:
        raise ValueError(f"Unknown rollin {rollin!r}")

    rewards = np.all(next_states == tasks.goals[:, None, :], axis=2).astype(np.int8)
    queries = index_state(q_idx, fam.size)
    labels = opt_action(queries, tasks.goals[:, None, :])
    return {
        "states": states.astype(np.int8),
        "actions": a.astype(np.int8),
        "next_states": next_states.astype(np.int8),
        "rewards": rewards,
        "query_states": queries.astype(np.int8),
        "labels": labels.astype(np.int8),
    }


def search_first_sides(tasks: DarkroomTasks, stream: str = "search/side") -> np.ndarray:
    """Per-task side (0 left / 1 right) that the systematic tour visits first."""
    return np.array([int(stream_rng(int(s), stream).integers(2)) for s in tasks.task_seeds])


def search_tour_table(tasks: DarkroomTasks, stream: str = "search/side") -> np.ndarray:
    """[B, episode_len] tour actions (padded with STAY) for the systematic search."""
    fam = tasks.family
    tours = {side: fam.search_tour(side) for side in (0, 1)}
    sides = search_first_sides(tasks, stream)
    table = np.full((len(tasks), fam.episode_len), STAY, dtype=np.int64)
    for i, side in enumerate(sides):
        tour = tours[side]
        table[i, : len(tour)] = tour
    return table
