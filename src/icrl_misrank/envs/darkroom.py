"""Task family two: tabular Dark Room with the public DPT semantics.

- Grid ``size x size``; the observation is the integer position ``(x, y)``
  (DPT's native state representation).
- Actions (DPT order): 0: x+1, 1: x-1, 2: y+1, 3: y-1, 4: stay; moves clip at walls.
- Reward 1 whenever the *next* state is the goal. Episodes do not terminate at
  the goal, so staying there keeps collecting reward.
- Every episode starts at a fixed start cell and lasts ``episode_len`` steps.

Main study ("mixture" goals): common goals are the cells at Manhattan distance
``goal_distance`` from the start that lie left of it (x < start_x); rare goals
are their mirror images (right of the start). Matched distance separates prior
effects from path length. ``reflect: true`` swaps the sides, which is
equivalent to applying the mirror transform to every agent's observations.
Only the side frequency changes at test time; the goal cells repeat across
splits (new histories do not imply new layouts).

Anchor ("heldout_cells" goals, ``kind: anchor_darkroom``): every cell can be a
goal; cells are split into train / held-out pools by shuffling with
``numpy.random.RandomState(0)`` as in the public ``darkroom_heldout`` script.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..utils.seeding import stream_rng

ACTION_DELTAS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]], dtype=np.int64)
N_ACTIONS = 5
STAY = 4


def state_index(xy: np.ndarray, size: int) -> np.ndarray:
    xy = np.asarray(xy)
    return xy[..., 0] * size + xy[..., 1]


def index_state(idx: np.ndarray, size: int) -> np.ndarray:
    idx = np.asarray(idx)
    return np.stack([idx // size, idx % size], axis=-1)


def all_states(size: int) -> np.ndarray:
    return index_state(np.arange(size * size), size)


def step_states(states: np.ndarray, actions: np.ndarray, size: int) -> np.ndarray:
    return np.clip(states + ACTION_DELTAS[actions], 0, size - 1)


def transition_table(size: int) -> np.ndarray:
    """[S, A] next-state index for every state/action."""
    states = all_states(size)
    nxt = np.clip(states[:, None, :] + ACTION_DELTAS[None, :, :], 0, size - 1)
    return state_index(nxt, size)


def opt_action(states: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """DPT's expert: close the x gap first, then y, then stay. Vectorised."""
    states = np.asarray(states)
    goals = np.asarray(goals)
    a = np.full(states.shape[:-1], STAY, dtype=np.int64)
    dx = goals[..., 0] - states[..., 0]
    dy = goals[..., 1] - states[..., 1]
    a = np.where(dy < 0, 3, a)
    a = np.where(dy > 0, 2, a)
    a = np.where(dx < 0, 1, a)
    a = np.where(dx > 0, 0, a)
    return a


def path_actions(src: Sequence[int], dst: Sequence[int]) -> list[int]:
    """x-first then y moves from ``src`` to ``dst`` (same convention as the expert)."""
    (x, y), (gx, gy) = src, dst
    out = [0 if gx > x else 1] * abs(gx - x)
    out += [2 if gy > y else 3] * abs(gy - y)
    return out


def markov_policy_value(policy: np.ndarray, goal_idx: np.ndarray, start_idx: int,
                        size: int, horizon: int) -> np.ndarray:
    """Exact expected episode return of a Markov policy table.

    policy: [B, S, A] action probabilities per state (rows sum to 1).
    Used for the oracle/random normalisers and for DPT continuations, whose
    policy is Markov within an episode because DPT keeps its context fixed
    until the episode ends.
    """
    B, S, A = policy.shape
    T = transition_table(size)                                   # [S, A]
    reward = (T[None, :, :] == goal_idx[:, None, None]).astype(np.float64)  # [B, S, A]
    move = np.zeros((S * A, S))                                  # one-hot next-state matrix
    move[np.arange(S * A), T.reshape(-1)] = 1.0
    p = np.zeros((B, S))
    p[:, start_idx] = 1.0
    value = np.zeros(B)
    for _ in range(horizon):
        joint = p[:, :, None] * policy                           # [B, S, A]
        value += (joint * reward).sum(axis=(1, 2))
        p = joint.reshape(B, S * A) @ move
    return value


def oracle_value(goal_idx: np.ndarray, start_idx: int, size: int, horizon: int) -> np.ndarray:
    """Optimal expected episode return with the goal known (finite-horizon DP)."""
    T = transition_table(size)
    B = len(goal_idx)
    reward = (T[None, :, :] == goal_idx[:, None, None]).astype(np.float64)
    V = np.zeros((B, size * size))
    for _ in range(horizon):
        V = (reward + V[:, T]).max(axis=2)
    return V[:, start_idx]


@dataclass
class DarkroomTasks:
    family: "DarkroomFamily"
    task_ids: np.ndarray        # [B] str
    task_seeds: np.ndarray      # [B] int64
    goals: np.ndarray           # [B, 2] (evaluator only)
    regime: np.ndarray          # [B] 1 rare, 0 common, -1 n/a
    oracle_return: np.ndarray = field(init=False)   # per-episode optimum
    random_return: np.ndarray = field(init=False)   # per-episode uniform-random value

    def __post_init__(self) -> None:
        fam = self.family
        gi = state_index(self.goals, fam.size)
        si = int(state_index(np.array(fam.start_xy), fam.size))
        self.oracle_return = oracle_value(gi, si, fam.size, fam.episode_len)
        uniform = np.full((len(gi), fam.n_states, N_ACTIONS), 1.0 / N_ACTIONS)
        self.random_return = markov_policy_value(uniform, gi, si, fam.size, fam.episode_len)

    def __len__(self) -> int:
        return len(self.task_ids)

    @property
    def goal_idx(self) -> np.ndarray:
        return state_index(self.goals, self.family.size)

    def step(self, states: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nxt = step_states(states, actions, self.family.size)
        reward = np.all(nxt == self.goals, axis=1).astype(np.float64)
        return nxt, reward

    def subset(self, idx: Sequence[int] | np.ndarray) -> "DarkroomTasks":
        idx = np.asarray(idx)
        return DarkroomTasks(self.family, self.task_ids[idx], self.task_seeds[idx],
                             self.goals[idx], self.regime[idx])


@dataclass(frozen=True)
class DarkroomFamily:
    name: str
    seed_namespace: str
    anchor: bool = False
    size: int = 5
    start: tuple | None = None          # None -> centre cell
    episode_len: int = 20
    goal_distance: int = 2
    reflect: bool = False
    heldout_fraction: float = 0.2       # anchor only

    state_dim = 2
    action_dim = N_ACTIONS

    @classmethod
    def from_config(cls, cfg: dict) -> "DarkroomFamily":
        gen = dict(cfg.get("generator", {}) or {})
        if "start" in gen and gen["start"] is not None:
            gen["start"] = tuple(gen["start"])
        allowed = {"size", "start", "episode_len", "goal_distance", "reflect", "heldout_fraction"}
        unknown = set(gen) - allowed
        if unknown:
            raise ValueError(f"Unknown darkroom generator options: {sorted(unknown)}")
        fam = cls(name=cfg["name"], seed_namespace=cfg.get("seed_namespace", cfg["name"]),
                  anchor=cfg["kind"] == "anchor_darkroom", **gen)
        if not fam.anchor:
            n = len(fam.common_goals)
            if n == 0:
                raise ValueError("No goals at this distance left of the start")
            tour = fam.search_tour(first_side=0)
            if len(tour) > fam.episode_len:
                raise ValueError(f"Systematic search tour ({len(tour)} steps) does not fit in an episode")
        return fam

    @property
    def kind(self) -> str:
        return "anchor_darkroom" if self.anchor else "darkroom"

    @property
    def has_regimes(self) -> bool:
        return not self.anchor

    @property
    def n_states(self) -> int:
        return self.size * self.size

    @property
    def start_xy(self) -> tuple[int, int]:
        if self.start is not None:
            return (int(self.start[0]), int(self.start[1]))
        c = self.size // 2
        return (c, c)

    @property
    def start_idx(self) -> int:
        sx, sy = self.start_xy
        return sx * self.size + sy

    def _side_goals(self, left: bool) -> list[tuple[int, int]]:
        sx, sy = self.start_xy
        cells = []
        for x in range(self.size):
            for y in range(self.size):
                if abs(x - sx) + abs(y - sy) == self.goal_distance and ((x < sx) if left else (x > sx)):
                    cells.append((x, y))
        return cells

    @property
    def common_goals(self) -> list[tuple[int, int]]:
        return self._side_goals(left=not self.reflect)

    @property
    def rare_goals(self) -> list[tuple[int, int]]:
        return self._side_goals(left=self.reflect)

    @property
    def candidate_goals(self) -> list[tuple[int, int]]:
        if self.anchor:
            return [tuple(s) for s in all_states(self.size).tolist()]
        return self.common_goals + self.rare_goals

    def goal_pool(self, pool: str) -> list[tuple[int, int]]:
        """Anchor goal pools, reproducing the public train/held-out split."""
        goals = np.array([[(j, i) for i in range(self.size)] for j in range(self.size)]).reshape(-1, 2)
        np.random.RandomState(seed=0).shuffle(goals)
        cut = int((1.0 - self.heldout_fraction) * len(goals))
        chosen = goals[:cut] if pool == "train" else goals[cut:]
        return [tuple(g) for g in chosen.tolist()]

    def task_params(self, task_seed: int, regime: int, pool: str | None = None) -> dict:
        rng = stream_rng(task_seed, "params")
        if self.anchor:
            cells = self.goal_pool(pool or "train")
            goal = cells[int(rng.integers(len(cells)))]
            return {"goal": list(goal), "regime": -1}
        cells = self.rare_goals if regime == 1 else self.common_goals
        goal = cells[int(rng.integers(len(cells)))]
        return {"goal": list(goal), "regime": int(regime)}

    def tasks_from_records(self, records: Sequence[dict]) -> DarkroomTasks:
        return DarkroomTasks(
            family=self,
            task_ids=np.array([r["task_id"] for r in records]),
            task_seeds=np.array([r["task_seed"] for r in records], dtype=np.int64),
            goals=np.array([r["goal"] for r in records], dtype=np.int64),
            regime=np.array([r["regime"] for r in records], dtype=int),
        )

    def search_tour(self, first_side: int) -> list[int]:
        """Action sequence visiting every candidate goal cell from the start.

        Cells on the first side (0 = left, 1 = right) are visited first, each
        side in nearest-neighbour order with a fixed tie-break. The tour uses no
        hidden information: only the public support of the goal distribution.
        """
        left, right = self._side_goals(True), self._side_goals(False)
        sides = [left, right] if first_side == 0 else [right, left]
        pos = self.start_xy
        actions: list[int] = []
        for cells in sides:
            todo = list(cells)
            while todo:
                todo.sort(key=lambda c: (abs(c[0] - pos[0]) + abs(c[1] - pos[1]), c[1], c[0]))
                nxt = todo.pop(0)
                actions += path_actions(pos, nxt)
                pos = nxt
        return actions
