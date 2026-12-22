"""Collect evaluation outputs across runs and compute the predeclared contrasts.

Every effect is computed *within* a training seed from paired tasks, then
summarised across seeds (see stats.py). Families are never pooled.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


from ..tasks.manifests import DEFAULT_PROTOCOL
from ..utils.io import load_table, read_json
from . import stats as S

TABLES = ("A", "C")
RESERVED = {"baselines", "analysis", "ledger", "tuning", "queues"}


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect(run_root: str | Path, experiment: str, phase: str) -> dict[str, pd.DataFrame]:
    exp = Path(run_root) / experiment
    out: dict[str, list] = {k: [] for k in TABLES}
    out.update({"selection": [], "selection_tasks": []})
    if not exp.exists():
        raise FileNotFoundError(f"No experiment directory {exp}")
    for run_dir in sorted(p for p in exp.iterdir() if p.is_dir() and p.name not in RESERVED):
        ev = run_dir / "eval" / phase
        if not (ev / "DONE").exists():
            continue
        for key in TABLES:
            path = ev / f"{key}.csv.gz"
            if path.exists():
                out[key].append(load_table(path))
        fam, method, seed = run_dir.name.split("__")
        ids = {"family": fam, "method": method, "seed": int(seed.lstrip("s"))}
        if (ev / "selection.json").exists():
            sel = read_json(ev / "selection.json")
            row = {**ids, "offline_selected": sel["offline_selected"], "online_selected": sel["online_selected"],
                   "offline_selected_curve": sel.get("offline_selected_curve"),
                   "online_selected_curve": sel.get("online_selected_curve"),
                   "regret_selected": sel.get("regret_selected")}
            for frac, sc in sel["scores"].items():
                for k, v in sc.items():
                    row[f"{k}@{frac}"] = v
            out["selection"].append(pd.DataFrame([row]))
        if (ev / "selection_tasks.csv.gz").exists():
            out["selection_tasks"].append(load_table(ev / "selection_tasks.csv.gz").assign(**ids))
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items()}


def _regret_col(df: pd.DataFrame) -> str:
    return "cum_regret_norm" if "cum_regret_norm" in df.columns and df["cum_regret_norm"].notna().any() else "norm_regret"


# --------------------------------------------------------------------------- H1

def h1_effects(A: pd.DataFrame, selection: pd.DataFrame, metric: str = "terminal_loss") -> pd.DataFrame:
    """Per seed and split: test metric of the offline-selected minus the online-selected checkpoint."""
    rows = []
    for _, s in selection.iterrows():
        sub = A[(A.family == s.family) & (A.method == s.method) & (A.seed == s.seed)]
        if sub.empty:
            continue
        for split, g in sub.groupby("split"):
            off = g[np.isclose(g.checkpoint, s.offline_selected)]
            on = g[np.isclose(g.checkpoint, s.online_selected)]
            if off.empty or on.empty:
                continue
            per_ckpt = g.groupby("checkpoint")[metric].mean()
            oracle = float(per_ckpt.idxmin())
            pair = S.paired_seed_effects(off, on, metric, keys=("task_id",))
            rare = pair.merge(off[["task_id", "regime"]], on="task_id")
            rows.append({"family": s.family, "method": s.method, "seed": s.seed, "split": split,
                         "q": float(g.q.iloc[0]), "metric": metric,
                         "offline_ckpt": s.offline_selected, "online_ckpt": s.online_selected,
                         "same_choice": bool(np.isclose(s.offline_selected, s.online_selected)),
                         "offline_value": float(off[metric].mean()), "online_value": float(on[metric].mean()),
                         "effect": float(pair["diff"].mean()),
                         "effect_rare": float(rare[rare.regime == 1]["diff"].mean()) if (rare.regime == 1).any() else np.nan,
                         "effect_common": float(rare[rare.regime == 0]["diff"].mean()) if (rare.regime == 0).any() else np.nan,
                         "oracle_ckpt": oracle,
                         "offline_excess_vs_oracle": float(off[metric].mean() - per_ckpt.min()),
                         "n_tasks": int(len(pair))})
    return pd.DataFrame(rows)


def summarise_effects(effects: pd.DataFrame, group: list[str], value: str = "effect", protocol: dict | None = None,
                      task_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    protocol = protocol or load_protocol()
    level = float(protocol["statistics"]["ci_level"])
    thr = float(protocol["thresholds"]["selection_failure"])
    rows = []
    for key, g in effects.groupby(group):
        key = key if isinstance(key, tuple) else (key,)
        ci = S.seed_interval(g[value].to_numpy(), level)
        rows.append({**dict(zip(group, key)), **{f"{k}": v for k, v in ci.items()},
                     "seeds_above_threshold": int((g[value] >= thr).sum()),
                     "seed_values": [round(float(x), 4) for x in g[value]]})
    return pd.DataFrame(rows)


def h1_task_rows(A: pd.DataFrame, selection: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Task-level paired differences (for the hierarchical bootstrap)."""
    out = []
    for _, s in selection.iterrows():
        sub = A[(A.family == s.family) & (A.method == s.method) & (A.seed == s.seed)]
        for split, g in sub.groupby("split"):
            off = g[np.isclose(g.checkpoint, s.offline_selected)]
            on = g[np.isclose(g.checkpoint, s.online_selected)]
            if off.empty or on.empty:
                continue
            pair = S.paired_seed_effects(off, on, metric, keys=("task_id",))
            pair["seed"], pair["split"] = s.seed, split
            pair["family"], pair["method"] = s.family, s.method
            out.append(pair)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------- H1 candidate pools (primary)

def _pick(cands: list[dict], key: str) -> dict:
    """argmin with ties to the earlier pool member, then the earlier checkpoint."""
    best = min(c[key] for c in cands)
    return min((c for c in cands if c[key] <= best + 1e-12), key=lambda c: (c["order"], c["checkpoint"]))


def pool_candidates(selection: pd.DataFrame, pools: dict, offline_key: str = "offline_curve",
                    online_key: str = "online_curve") -> pd.DataFrame:
    """Validation scores of every (pool, seed, pretraining recipe, checkpoint) candidate."""
    rows = []
    if selection.empty:
        return pd.DataFrame()
    for fam, pool in (pools or {}).items():
        members = list(pool["methods"])
        sub = selection[(selection.family == fam) & selection.method.isin(members)]
        for _, r in sub.iterrows():
            for col in r.index:
                if not col.startswith(f"{offline_key}@") or pd.isna(r[col]):
                    continue
                frac = col.split("@", 1)[1]
                on = r.get(f"{online_key}@{frac}")
                if on is None or pd.isna(on):
                    continue
                rows.append({"family": fam, "pool": pool["name"], "seed": int(r.seed), "method": r.method,
                             "order": members.index(r.method), "checkpoint": float(frac),
                             "offline": float(r[col]), "online": float(on)})
    return pd.DataFrame(rows)


def pool_selection(selection: pd.DataFrame, pools: dict, offline_key: str = "offline_curve",
                   online_key: str = "online_curve") -> pd.DataFrame:
    """Per H1 pool and seed: the offline and the online pick among every (recipe, checkpoint) candidate.

    ``pools`` is ``protocol.yaml: primary.h1_pools``. A seed whose pool is incomplete (a recipe
    not trained or not evaluated) is listed with ``complete = False`` and never used for effects.
    """
    cands = pool_candidates(selection, pools, offline_key, online_key)
    rows = []
    for fam, pool in (pools or {}).items():
        members = list(pool["methods"])
        seeds = sorted(set(selection[(selection.family == fam) & selection.method.isin(members)].seed)) \
            if not selection.empty else []
        for seed in seeds:
            g = cands[(cands.family == fam) & (cands.seed == seed)] if not cands.empty else cands
            scored = set(g.method) if not g.empty else set()
            runs = set(selection[(selection.family == fam) & (selection.seed == seed)].method) & set(members)
            row = {"family": fam, "method": pool["name"], "seed": int(seed), "members": members,
                   "complete": scored == set(members),
                   "missing": sorted(set(members) - runs),            # no evaluated run for this seed
                   "unscored": sorted(runs - scored)}                 # run lacks the selector scores (older selection.json)
            if row["complete"]:
                c = g.to_dict("records")
                off, on = _pick(c, "offline"), _pick(c, "online")
                row.update({"offline_method": off["method"], "offline_ckpt": off["checkpoint"],
                            "online_method": on["method"], "online_ckpt": on["checkpoint"], "n_candidates": len(c)})
            rows.append(row)
    return pd.DataFrame(rows)


def _pool_pairs(A: pd.DataFrame, pool_sel: pd.DataFrame, metric: str):
    """Yield (selection row, split, test rows of the offline pick, of the online pick, of all candidates)."""
    if A.empty or pool_sel.empty or "offline_method" not in pool_sel.columns:
        return
    for _, s in pool_sel[pool_sel.complete].iterrows():
        sub = A[(A.family == s.family) & (A.seed == s.seed) & A.method.isin(s.members)]
        for split, g in sub.groupby("split"):
            off = g[(g.method == s.offline_method) & np.isclose(g.checkpoint, s.offline_ckpt)]
            on = g[(g.method == s.online_method) & np.isclose(g.checkpoint, s.online_ckpt)]
            if off.empty or on.empty or g[metric].isna().all():
                continue
            yield s, split, off, on, g


def h1_pool_effects(A: pd.DataFrame, pool_sel: pd.DataFrame, metric: str = "terminal_loss") -> pd.DataFrame:
    """Primary H1: test metric of the pool's offline pick minus its online pick, paired by task, per seed."""
    rows = []
    for s, split, off, on, g in _pool_pairs(A, pool_sel, metric):
        per_cand = g.groupby(["method", "checkpoint"])[metric].mean()
        oracle = per_cand.idxmin()
        pair = S.paired_seed_effects(off, on, metric, keys=("task_id",))
        rare = pair.merge(off[["task_id", "regime"]], on="task_id")
        rows.append({"family": s.family, "method": s.method, "seed": s.seed, "split": split,
                     "q": float(g.q.iloc[0]), "metric": metric,
                     "offline_ckpt": f"{s.offline_method}@{s.offline_ckpt:.2f}",
                     "online_ckpt": f"{s.online_method}@{s.online_ckpt:.2f}",
                     "same_choice": bool(s.offline_method == s.online_method and np.isclose(s.offline_ckpt, s.online_ckpt)),
                     "offline_value": float(off[metric].mean()), "online_value": float(on[metric].mean()),
                     "effect": float(pair["diff"].mean()),
                     "effect_rare": float(rare[rare.regime == 1]["diff"].mean()) if (rare.regime == 1).any() else np.nan,
                     "effect_common": float(rare[rare.regime == 0]["diff"].mean()) if (rare.regime == 0).any() else np.nan,
                     "oracle_ckpt": f"{oracle[0]}@{oracle[1]:.2f}",
                     "offline_excess_vs_oracle": float(off[metric].mean() - per_cand.min()),
                     "n_tasks": int(len(pair))})
    return pd.DataFrame(rows)


def h1_pool_task_rows(A: pd.DataFrame, pool_sel: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Task-level paired differences of the pool picks (for the hierarchical bootstrap)."""
    out = []
    for s, split, off, on, _ in _pool_pairs(A, pool_sel, metric):
        pair = S.paired_seed_effects(off, on, metric, keys=("task_id",))
        pair["seed"], pair["split"], pair["family"], pair["method"] = s.seed, split, s.family, s.method
        out.append(pair)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------- H1 estimand: expected pick (primary)
#
# Revised after pilot2, before locking (PROTOCOL.md section 9): a selector's pick can hinge on score
# differences far below their standard error (pilot2 Dark Room: 2e-6 offline gap, SE 4e-6). Each selector
# is therefore scored by the expected test metric of its pick over bootstrap resamples of the validation
# tasks: the same selector, averaged over its own validation noise. A robust pick gets weight 1 and the
# estimand equals the plain argmin, which stays reported as a sensitivity analysis.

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


def _mixture_label(keys: list[tuple[str, float]], w: np.ndarray) -> str:
    parts = sorted(((float(x), k) for k, x in zip(keys, w) if x > 0), key=lambda t: (-t[0], t[1]))
    return " + ".join(f"{m}@{c:.2f} ({x:.3f})" for x, (m, c) in parts)


def _pool_mixtures(A: pd.DataFrame, weights: pd.DataFrame, metric: str):
    """Yield per pool, seed and split: per-task test metric of the expected offline and online pick."""
    if A.empty or weights is None or weights.empty:
        return
    for (fam, pool, seed), w in weights.groupby(["family", "pool", "seed"], sort=True):
        w = w.sort_values(["order", "checkpoint"])
        keys = [(m, round(float(c), 4)) for m, c in zip(w.method, w.checkpoint)]
        w_off, w_on = w.w_offline.to_numpy(), w.w_online.to_numpy()
        used = [i for i in range(len(keys)) if w_off[i] > 0 or w_on[i] > 0]
        sub = A[(A.family == fam) & (A.seed == seed) & A.method.isin(set(w.method))]
        for split, g in sub.groupby("split"):
            if g[metric].isna().all():
                continue
            g = g.assign(_ck=g.checkpoint.astype(float).round(4))
            T = g.pivot_table(index="task_id", columns=["method", "_ck"], values=metric, aggfunc="mean")
            if any(keys[i] not in T.columns for i in used):
                continue
            X = T[[keys[i] for i in used]].dropna()
            off, on = X.to_numpy() @ w_off[used], X.to_numpy() @ w_on[used]
            regime = g.groupby("task_id").regime.first().reindex(X.index)
            frame = pd.DataFrame({"task_id": X.index, "regime": regime.to_numpy(), f"{metric}_a": off,
                                  f"{metric}_b": on, "diff": off - on})
            per_cand = g.groupby(["method", "_ck"])[metric].mean()
            yield {"family": fam, "pool": pool, "seed": int(seed), "split": split, "q": float(g.q.iloc[0]),
                   "frame": frame, "per_cand": per_cand, "same_choice": bool(np.allclose(w_off, w_on)),
                   "offline_label": _mixture_label(keys, w_off), "online_label": _mixture_label(keys, w_on)}


def h1_pool_expected_effects(A: pd.DataFrame, weights: pd.DataFrame, metric: str = "terminal_loss") -> pd.DataFrame:
    """Primary H1 estimand: expected test metric of the offline pick minus that of the online pick, per seed."""
    rows = []
    for x in _pool_mixtures(A, weights, metric):
        f, per_cand = x["frame"], x["per_cand"]
        oracle = per_cand.idxmin()
        rows.append({"family": x["family"], "method": x["pool"], "seed": x["seed"], "split": x["split"], "q": x["q"],
                     "metric": metric, "offline_ckpt": x["offline_label"], "online_ckpt": x["online_label"],
                     "same_choice": x["same_choice"],
                     "offline_value": float(f[f"{metric}_a"].mean()), "online_value": float(f[f"{metric}_b"].mean()),
                     "effect": float(f["diff"].mean()),
                     "effect_rare": float(f[f.regime == 1]["diff"].mean()) if (f.regime == 1).any() else np.nan,
                     "effect_common": float(f[f.regime == 0]["diff"].mean()) if (f.regime == 0).any() else np.nan,
                     "oracle_ckpt": f"{oracle[0]}@{oracle[1]:.2f}",
                     "offline_excess_vs_oracle": float(f[f"{metric}_a"].mean() - per_cand.min()),
                     "n_tasks": int(len(f))})
    return pd.DataFrame(rows)


def h1_pool_expected_task_rows(A: pd.DataFrame, weights: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Task-level paired differences of the expected picks (for the hierarchical bootstrap)."""
    out = [x["frame"].assign(seed=x["seed"], split=x["split"], family=x["family"], method=x["pool"])
           for x in _pool_mixtures(A, weights, metric)]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------- H2

def h2_effects(C: pd.DataFrame, metric: str = "terminal_loss", selected_by: str = "offline_selected") -> pd.DataFrame:
    if C.empty:
        return pd.DataFrame()
    C = C.copy()
    if "selected_by" not in C.columns:
        C["selected_by"] = "fixed"
    C["selected_by"] = C["selected_by"].fillna("fixed")
    C = C[C.selected_by.isin([selected_by, "fixed"])]
    rows = []
    for (fam, method, seed, split), g in C.groupby(["family", "method", "seed", "split"]):
        ctrl = g[g.branch == "control"].set_index("task_id")
        for branch, gb in g.groupby("branch"):
            if branch == "control":
                continue
            gb = gb.set_index("task_id")
            diff = (gb[metric] - ctrl[metric]).dropna()
            rare_ids = ctrl.index[ctrl.regime == 1]
            rows.append({"family": fam, "method": method, "seed": seed, "split": split, "branch": branch,
                         "metric": metric, "effect": float(diff.mean()),
                         "effect_rare": float(diff.reindex(rare_ids).mean()) if len(rare_ids) else np.nan})
        if {"explore_retain", "explore_drop", "control_mask"} <= set(g.branch):
            b = {k: v.set_index("task_id")[metric] for k, v in g.groupby("branch")}
            info = (b["explore_retain"] - b["explore_drop"]) - (b["control"] - b["control_mask"])
            rows.append({"family": fam, "method": method, "seed": seed, "split": split,
                         "branch": "information_contrast", "metric": metric, "effect": float(info.mean()),
                         "effect_rare": float(info.reindex(ctrl.index[ctrl.regime == 1]).mean())})
    return pd.DataFrame(rows)
