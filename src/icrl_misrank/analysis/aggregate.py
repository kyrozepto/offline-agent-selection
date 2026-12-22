"""Candidate selection and stratified bootstrap weights."""
import zlib

import numpy as np
import pandas as pd


def _task_score_columns(df: pd.DataFrame, key: str) -> list[str]:
    """Per-task columns of ``selection_tasks.csv.gz`` that make up a selector score (eval/selection.py)."""
    cols = [c for c in df.columns if df[c].notna().any()]
    if key == "offline_curve":
        return [c for c in cols if c.startswith("offline_loss_")]
    if key == "online_curve":
        return [c for c in cols if c.startswith("online_loss_at_")]
    if key == "online":
        return ["online_terminal_loss"]
    if key == "offline":                                               # the longest supplied history
        return sorted([c for c in cols if c.startswith("offline_loss_")], key=lambda c: int(c.rsplit("_", 1)[1][1:]))[-1:]
    raise ValueError(f"unknown selector score {key!r}")


def _weighted_score(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Selector score under task weights ``W`` (replicates x tasks): mean over columns of the weighted task mean."""
    ok = np.isfinite(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((W @ np.where(ok, X, 0.0)) / (W @ ok.astype(float))).mean(axis=1)


def _task_weights(strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap count weights (n_boot x tasks): tasks resampled with replacement within each stratum."""
    W = np.zeros((n_boot, len(strata)))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    return W


def _first_argmin(S: np.ndarray) -> np.ndarray:
    """Row-wise argmin with ties (within 1e-12) to the earliest column, as ``_pick`` (columns in pool order)."""
    S = np.where(np.isfinite(S), S, np.inf)
    return np.argmax(S <= S.min(axis=1, keepdims=True) + 1e-12, axis=1)


def pool_pick_weights(sel_tasks: pd.DataFrame, pools: dict, offline_key: str = "offline_curve",
                      online_key: str = "online_curve", n_boot: int = 2000, rng_seed: int = 0,
                      stratify: str | None = "regime") -> pd.DataFrame:
    """Pick frequencies of both H1 selectors under resampling of the validation tasks.

    Per pool, seed and candidate: the selector scores on the original tasks (as ``pool_candidates``),
    whether the candidate is the plain pick (as ``pool_selection``), and how often it is picked over
    ``n_boot`` resamples (``w_offline`` / ``w_online``; tasks drawn with replacement within ``stratify``
    strata, the same resample for both selectors, the generator seeded by ``rng_seed``, family and seed).
    A seed whose pool is incomplete, or whose candidates saw different tasks, gets no rows.
    """
    if sel_tasks is None or sel_tasks.empty:
        return pd.DataFrame()
    rows = []
    for fam, pool in (pools or {}).items():
        members = list(pool["methods"])
        sub = sel_tasks[(sel_tasks.family == fam) & sel_tasks.method.isin(members)]
        for seed, g in sub.groupby("seed"):
            if set(g.method) != set(members):
                continue
            cands = sorted({(members.index(m), float(c), m) for m, c in zip(g.method, g.checkpoint)})
            per = {(m, float(c)): x.set_index("task_id").sort_index() for (m, c), x in g.groupby(["method", "checkpoint"])}
            ids = per[(cands[0][2], cands[0][1])].index
            if any(not per[(m, c)].index.equals(ids) for _, c, m in cands):
                continue
            first = per[(cands[0][2], cands[0][1])]
            strata = first[stratify].to_numpy() if stratify else np.zeros(len(ids))
            rng = np.random.default_rng([int(rng_seed), zlib.crc32(fam.encode()), int(seed)])
            W = np.vstack([np.ones(len(ids)), _task_weights(strata, n_boot, rng)])   # row 0: the original tasks
            scores, picks = {}, {}
            for role, key in (("offline", offline_key), ("online", online_key)):
                cols = _task_score_columns(g, key)
                S = np.column_stack([_weighted_score(per[(m, c)][cols].to_numpy(dtype=float), W) for _, c, m in cands])
                scores[role], picks[role] = S[0], _first_argmin(S)
            for i, (order, c, m) in enumerate(cands):
                rows.append({"family": fam, "pool": pool["name"], "seed": int(seed), "method": m, "order": order,
                             "checkpoint": c, "offline": float(scores["offline"][i]), "online": float(scores["online"][i]),
                             "offline_pick": bool(picks["offline"][0] == i), "online_pick": bool(picks["online"][0] == i),
                             "w_offline": float(np.mean(picks["offline"][1:] == i)),
                             "w_online": float(np.mean(picks["online"][1:] == i)),
                             "n_boot": int(n_boot), "n_tasks": len(ids)})
    return pd.DataFrame(rows)
