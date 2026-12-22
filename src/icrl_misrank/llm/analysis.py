"""Analysis of the LLM study: selection effects, rank agreement, the covariance criterion, forks,
the collector x exploiter decomposition and the prospective probe test (E5).

Inputs: ``<run_root>/<experiment>/<candidate>/<env>/<phase>/`` folders written by ``evaluate.py``.
Everything predeclared is read from protocol/llm/protocol.yaml.

Estimand (as in the organism): each selector is scored by the expected test loss of its pick when the
validation tasks are resampled (pick frequencies over stratified bootstrap replicates, the same draws for
every selector); the plain argmin is reported as a sensitivity row. Effects are paired by test task within a
replication group (an e2 seed); groups are summarised by t intervals over seeds and a hierarchical
bootstrap; the zoo (one group) gets task-bootstrap intervals and is descriptive.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..analysis import stats as S
from ..analysis.aggregate import _first_argmin, _task_weights, _weighted_score
from ..utils.io import load_table, read_json, save_table, write_json
from .config import LLM_PROTOCOL

META_COLS = ("candidate", "env", "pool", "seed", "recipe", "checkpoint", "size_b", "org", "stage", "model")


def load_protocol(path: str | Path = LLM_PROTOCOL) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- collect

def collect(run_root: str | Path, experiments: list[str], phase: str) -> dict[str, pd.DataFrame]:
    out: dict[str, list] = {"valid": [], "online": [], "forks": [], "decomp": [], "cost": [], "meta": []}
    for exp in experiments:
        root = Path(run_root) / exp
        if not root.exists():
            continue
        for meta_path in sorted(root.glob(f"*/*/{phase}/meta.json")):
            d = meta_path.parent
            meta = read_json(meta_path)
            ids = {"candidate": meta.get("name", d.parents[1].name), "env": meta.get("env", d.parent.name),
                   "pool": "|".join(meta.get("pool", [])), "seed": int(meta.get("seed") or 0),
                   "recipe": meta.get("recipe") or "", "checkpoint": float(meta.get("checkpoint") or 0.0),
                   "size_b": float(meta.get("size_b") or np.nan), "org": meta.get("org") or "",
                   "stage": meta.get("stage") or "", "model": meta.get("model") or "", "experiment": exp}
            out["meta"].append(pd.DataFrame([ids]))
            if (d / "valid.csv.gz").exists():
                out["valid"].append(load_table(d / "valid.csv.gz").assign(**ids))
            for f in sorted(d.glob("online_*.csv.gz")):
                out["online"].append(load_table(f).assign(**ids))
            for key in ("forks", "decomp"):
                if (d / f"{key}.csv.gz").exists():
                    out[key].append(load_table(d / f"{key}.csv.gz").assign(**ids))
            if (d / "cost.json").exists():
                for part, row in read_json(d / "cost.json").items():
                    out["cost"].append(pd.DataFrame([{**ids, "part": part, **row}]))
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items()}


def pool_members(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["pool"].astype(str).str.split("|").apply(lambda xs: tag in xs)]


def _groups(df: pd.DataFrame, pool_cfg: dict):
    if pool_cfg.get("group_by", "none") == "seed":
        yield from df.groupby("seed")
    else:
        yield 0, df


def _order(cands: pd.DataFrame, pool_cfg: dict) -> list[str]:
    """Candidates in tie-break order: recipe order (if declared), then checkpoint, then name."""
    order = list(pool_cfg.get("order") or [])
    def key(r):
        return (order.index(r.recipe) if r.recipe in order else len(order), r.checkpoint, r.candidate)
    rows = cands.drop_duplicates("candidate")
    return [r.candidate for r in sorted(rows.itertuples(), key=key)]


# --------------------------------------------------------------------------- selectors

def _selector_matrix(per: dict[str, pd.DataFrame], cands: list[str], spec: dict, W: np.ndarray,
                     n_tasks: int | None = None) -> np.ndarray:
    """[R, C] selector scores under task weights W (R replicates x tasks)."""
    cols = []
    for c in cands:
        df = per[c]
        score = np.zeros(W.shape[0])
        for col, coef in spec["terms"]:
            x = df[col].to_numpy(dtype=float).copy()
            if spec.get("restrict"):
                x[~df[spec["restrict"]].to_numpy(dtype=bool)] = np.nan
            if n_tasks is not None:
                x[n_tasks:] = np.nan
            score = score + float(coef) * _weighted_score(x[:, None], W)
        cols.append(score)
    return np.column_stack(cols)


def pick_weights(valid: pd.DataFrame, protocol: dict, pool_name: str, selectors: dict | None = None,
                 n_tasks: dict | None = None) -> pd.DataFrame:
    """Per pool group, env, selector and candidate: original score, plain pick, expected-pick weight."""
    pool_cfg = protocol["pools"][pool_name]
    selectors = selectors or protocol["selectors"]
    boot = protocol["primary"]["h1"]["bootstrap"]
    sub = pool_members(valid, pool_cfg["tag"])
    rows = []
    if sub.empty:
        return pd.DataFrame()
    for (env,), g_env in sub.groupby(["env"]):
        for group, g in _groups(g_env, pool_cfg):
            cands = _order(g, pool_cfg)
            if len(cands) < 2:
                continue
            per = {c: x.set_index("task_id").sort_index() for c, x in g.groupby("candidate")}
            ids = per[cands[0]].index
            if any(not per[c].index.equals(ids) for c in cands):
                continue                                   # candidates saw different tasks: never compared
            strata = per[cands[0]][boot.get("stratify") or "regime"].to_numpy() if boot.get("stratify") else np.zeros(len(ids))
            rng = np.random.default_rng([int(boot["rng_seed"]), zlib.crc32(f"{pool_name}/{env}".encode()), int(group)])
            W = np.vstack([np.ones(len(ids)), _task_weights(strata, int(boot["replicates"]), rng)])
            for sel, spec in selectors.items():
                n = (n_tasks or {}).get((env, sel))
                Smat = _selector_matrix(per, cands, spec, W, n)
                if not np.isfinite(Smat[0]).any():
                    continue
                picks = _first_argmin(Smat)
                for i, c in enumerate(cands):
                    rows.append({"pool": pool_name, "env": env, "group": int(group), "selector": sel, "candidate": c,
                                 "order": i, "score": float(Smat[0, i]), "plain_pick": bool(picks[0] == i),
                                 "w": float(np.mean(picks[1:] == i)), "n_tasks": int(n or len(ids))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- test-time effects

def _test_matrix(online: pd.DataFrame, cands: list[str], metric: str) -> pd.DataFrame:
    T = online.pivot_table(index="task_id", columns="candidate", values=metric, aggfunc="mean")
    return T[[c for c in cands if c in T.columns]].dropna()


def selection_outcomes(online: pd.DataFrame, weights: pd.DataFrame, metric: str = "terminal_loss") -> pd.DataFrame:
    """Per pool group, env, split and selector: expected test loss of its pick, plain-pick loss, regret, tau."""
    rows = []
    if weights.empty or online.empty:
        return pd.DataFrame()
    for (pool, env, group), w in weights.groupby(["pool", "env", "group"]):
        cands = list(w[w.selector == w.selector.iloc[0]].sort_values("order").candidate)
        sub = online[(online.env == env) & online.candidate.isin(cands)]
        for split, g in sub.groupby("split"):
            T = _test_matrix(g, cands, metric)
            if T.shape[1] != len(cands):
                continue
            means = T.mean(axis=0)
            best = float(means.min())
            for sel, ws in w.groupby("selector"):
                ws = ws.set_index("candidate").loc[cands]
                exp_loss = T.to_numpy() @ ws.w.to_numpy()
                plain = ws.index[ws.plain_pick.to_numpy()][0]
                rows.append({"pool": pool, "env": env, "group": int(group), "split": split, "selector": sel,
                             "expected_loss": float(exp_loss.mean()), "plain_pick": plain,
                             "plain_loss": float(means[plain]), "best_loss": best,
                             "selection_regret": float(exp_loss.mean() - best),
                             "kendall_tau": float(S_kendall(ws.score.to_numpy(), means.to_numpy())),
                             "n_candidates": len(cands), "n_tasks": int(len(T))})
    return pd.DataFrame(rows)


def S_kendall(a, b) -> float:
    from scipy import stats as st

    ok = np.isfinite(a) & np.isfinite(b)
    return float(st.kendalltau(a[ok], b[ok])[0]) if ok.sum() >= 3 else np.nan


def paired_effects(online: pd.DataFrame, weights: pd.DataFrame, sel_a: str, sel_b: str,
                   metric: str = "terminal_loss") -> pd.DataFrame:
    """Task-level paired differences: expected test loss of sel_a's pick minus sel_b's pick."""
    out = []
    for (pool, env, group), w in weights.groupby(["pool", "env", "group"]):
        wa = w[w.selector == sel_a].sort_values("order")
        wb = w[w.selector == sel_b].sort_values("order")
        if wa.empty or wb.empty:
            continue
        cands = list(wa.candidate)
        sub = online[(online.env == env) & online.candidate.isin(cands)]
        for split, g in sub.groupby("split"):
            T = _test_matrix(g, cands, metric)
            if T.shape[1] != len(cands):
                continue
            a, b = T.to_numpy() @ wa.w.to_numpy(), T.to_numpy() @ wb.w.to_numpy()
            reg = g.groupby("task_id").regime.first().reindex(T.index).to_numpy()
            out.append(pd.DataFrame({"pool": pool, "env": env, "seed": int(group), "split": split, "task_id": T.index,
                                     "regime": reg, "a": a, "b": b, "diff": a - b}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def use_scores(valid: pd.DataFrame, protocol: dict, pool_name: str) -> pd.DataFrame:
    """How well each candidate uses evidence it did not collect, per env: 0 = prior-only answers, 1 = Bayes.

    On the full-length supplied histories of S1 (the same histories for every candidate),
    ``use = (L0 - L) / (L0 - L_bayes)`` with ``L`` the candidate's decision loss, ``L_bayes`` the Bayes
    answer's loss under the stated prior on those histories, and ``L0`` the loss of answering from the stated
    prior alone (q_train makes every common hypothesis MAP, so that answer is wrong exactly on the rare tasks).
    """
    pool_cfg = protocol["pools"][pool_name]
    sub = pool_members(valid, pool_cfg["tag"])
    rows = []
    for env, g_env in sub.groupby("env"):
        T = max((int(c.rsplit("L", 1)[1]) for c in g_env.columns
                 if c.startswith("offline_loss_L") and g_env[c].notna().any()), default=None)
        if T is None:
            continue
        for group, g in _groups(g_env, pool_cfg):
            for cand, c in g.groupby("candidate"):
                L0 = float((c.regime == 1).mean())
                L, B = float(c[f"offline_loss_L{T}"].mean()), float(c[f"offline_bayes_L{T}"].mean())
                rows.append({"pool": pool_name, "env": env, "group": int(group), "candidate": cand, "length": T,
                             "loss": L, "bayes_loss": B, "prior_only_loss": L0,
                             "use_score": (L0 - L) / (L0 - B) if L0 - B > 1e-9 else np.nan})
    return pd.DataFrame(rows)


def env_eligibility(uses: pd.DataFrame, protocol: dict) -> pd.DataFrame:
    """H1 environments: the mean over groups (e2 seeds) of the best candidate's use score reaches the floor.

    Decided on validation data only. An environment below the floor cannot separate collection from use (no
    candidate uses evidence), so its H1 effect is reported as exploratory and leaves the Holm family.
    """
    rule = protocol["primary"]["h1"]["eligibility"]
    sub = uses[uses.pool == protocol["primary"]["h1"]["pool"]] if not uses.empty else uses
    rows = []
    for env in protocol["design"]["envs"]:
        g = sub[sub.env == env] if not sub.empty else sub
        best = g.groupby("group").use_score.max() if not g.empty else pd.Series(dtype=float)
        val = float(best.mean()) if len(best) else np.nan
        rows.append({"env": env, "best_use_score_mean": val, "n_groups": int(len(best)), "floor": float(rule["min"]),
                     "eligible": bool(np.isfinite(val) and val >= float(rule["min"]))})
    return pd.DataFrame(rows)


def summarise_paired(task_rows: pd.DataFrame, protocol: dict, holm_split: str | None = None,
                     holm_envs: set[str] | None = None) -> pd.DataFrame:
    level = float(protocol["statistics"]["ci_level"])
    thr = float(protocol["thresholds"]["selection_failure"])
    rows = []
    if task_rows.empty:
        return pd.DataFrame()
    for (pool, env, split), g in task_rows.groupby(["pool", "env", "split"]):
        seed_means = g.groupby("seed")["diff"].mean()
        ci = S.seed_interval(seed_means.to_numpy(), level)
        boot = S.hierarchical_bootstrap(g, "diff", n_boot=int(protocol["statistics"]["bootstrap_replicates"]), level=level)
        rows.append({"pool": pool, "env": env, "split": split, **ci, "boot_lo": boot["lo"], "boot_hi": boot["hi"],
                     "effect_rare": float(g[g.regime == 1]["diff"].mean()) if (g.regime == 1).any() else np.nan,
                     "effect_common": float(g[g.regime == 0]["diff"].mean()) if (g.regime == 0).any() else np.nan,
                     "groups_above_threshold": int((seed_means >= thr).sum()),
                     "group_values": [round(float(x), 4) for x in seed_means]})
    df = pd.DataFrame(rows)
    if holm_split and not df.empty:
        df["h1_eligible"] = [holm_envs is None or r.env in holm_envs for r in df.itertuples()]
        prim = df[(df.split == holm_split) & df.h1_eligible]
        adj = S.holm({f"{r.pool}/{r.env}": r.p for r in prim.itertuples()})
        df["holm_p"] = [adj.get(f"{r.pool}/{r.env}", np.nan) if r.split == holm_split else np.nan for r in df.itertuples()]
    return df


# --------------------------------------------------------------------------- theory link (C1)

def covariance_table(valid: pd.DataFrame, protocol: dict, pool_name: str) -> pd.DataFrame:
    """Proposition 2 per pool group and env: U = S1 offline curve, L = online validation loss, D = L - U."""
    pool_cfg = protocol["pools"][pool_name]
    sub = pool_members(valid, pool_cfg["tag"])
    rows = []
    for (env,), g_env in sub.groupby(["env"]):
        for group, g in _groups(g_env, pool_cfg):
            m = g.groupby("candidate")[["offline_curve", "online_terminal_loss"]].mean()
            if len(m) < 3:
                continue
            U, L = m.offline_curve.to_numpy(), m.online_terminal_loss.to_numpy()
            D = L - U
            var_u = float(np.var(U))
            cov = float(np.mean((U - U.mean()) * (D - D.mean())))
            rows.append({"pool": pool_name, "env": env, "group": int(group), "n_candidates": len(m), "var_U": var_u,
                         "cov_UD": cov, "kappa": -cov / var_u if var_u > 0 else np.nan,
                         "kendall_tau_valid": S_kendall(U, L), "valid_regret": float(L[np.argmin(U)] - L.min())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- forks and decomposition (C4)

def fork_effects(forks: pd.DataFrame, metric: str = "terminal_loss") -> pd.DataFrame:
    rows = []
    if forks.empty:
        return pd.DataFrame()
    for (cand, env), g in forks.groupby(["candidate", "env"]):
        P = g.pivot_table(index="task_id", columns="branch", values=metric, aggfunc="mean")
        if "control" not in P.columns:
            continue
        row = {"candidate": cand, "env": env, "seed": int(g.seed.iloc[0]), "pool": g["pool"].iloc[0], "n_tasks": len(P)}
        for b in P.columns:
            row[f"{b}"] = float(P[b].mean())
            if b != "control":
                d = (P[b] - P["control"]).to_numpy()
                row[f"{b}_vs_control"] = float(d.mean())
                row[f"{b}_vs_control_se"] = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
        if {"explore_retain", "explore_drop", "control_mask"} <= set(P.columns):
            ic = (P.explore_retain - P.explore_drop) - (P.control - P.control_mask)
            row["information_contrast"] = float(ic.mean())
            row["information_contrast_se"] = float(ic.std(ddof=1) / np.sqrt(len(ic))) if len(ic) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def decomposition_table(decomp: pd.DataFrame) -> pd.DataFrame:
    if decomp.empty:
        return pd.DataFrame()
    cols = ["L_mm", "L_mo", "L_om", "L_oo", "missing_evidence", "misused_evidence"]
    m = decomp.groupby(["candidate", "env", "pool", "seed"])[cols].mean().reset_index()
    rare = decomp[decomp.regime == 1].groupby(["candidate", "env"])[["missing_evidence", "misused_evidence"]].mean()
    rare.columns = [f"{c}_rare" for c in rare.columns]
    return m.merge(rare.reset_index(), on=["candidate", "env"], how="left")


# --------------------------------------------------------------------------- E5 prospective probe rule (C5)

def candidate_features(valid: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    return valid.groupby(["candidate", "env"])[features + [target]].mean().reset_index()


def fit_rule(valid: pd.DataFrame, protocol: dict, pools: list[str]) -> dict:
    """Ridge rule on candidate-level validation features, z-scored within env (protocol e5)."""
    e5 = protocol["e5"]
    feats, target, lam = list(e5["features"]), e5["target"], float(e5["ridge_lambda"])
    frames = [pool_members(valid, protocol["pools"][p]["tag"]) for p in pools]
    data = candidate_features(pd.concat(frames, ignore_index=True).drop_duplicates(["candidate", "env", "task_id"]),
                              feats, target)
    Z, y = [], []
    for env, g in data.groupby("env"):
        X = g[feats].to_numpy(float)
        Z.append((X - X.mean(0)) / (X.std(0) + 1e-12))
        t = g[target].to_numpy(float)
        y.append((t - t.mean()) / (t.std() + 1e-12))
    Z, y = np.vstack(Z), np.concatenate(y)
    coef = np.linalg.solve(Z.T @ Z + lam * np.eye(len(feats)), Z.T @ y)
    pred = Z @ coef
    return {"features": feats, "coef": [float(c) for c in coef], "ridge_lambda": lam, "target": target,
            "standardise_within": "env (z-score across the ranked candidates)", "fit_pools": pools,
            "n_rows": int(len(y)), "fit_r2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
            "fit_candidates": sorted(data.candidate.unique().tolist())}


def rule_selector(rule: dict, valid_pool_env: pd.DataFrame) -> dict:
    """The rule as a linear selector spec for one (pool group, env): coef_j / sd_j on each feature's mean."""
    m = valid_pool_env.groupby("candidate")[rule["features"]].mean()
    sd = m.std(ddof=0).to_numpy() + 1e-12
    return {"terms": [[f, float(c / s)] for f, c, s in zip(rule["features"], rule["coef"], sd)]}


def matched_budget_tasks(cost: pd.DataFrame, protocol: dict, n_valid: int, selectors: list[str]) -> dict:
    """Tasks per selector so that every selector spends the same validation tokens: e5.cost_budget x oracle."""
    budget_frac = float(protocol["e5"]["cost_budget"])
    out = {}
    if cost.empty:
        return out
    part_of = {"S1_offline_curve": ["S1"], "S1_offline_full": ["S1"], "S2_demo_nll": ["S2"], "S3_fullinfo": ["S3"],
               "S4_online_pilot": ["oracle"], "E5_rule": ["S1", "S5"]}
    for env, g in cost.groupby("env"):
        per_task = g.groupby("part").prompt_tokens.median() / max(1, n_valid)
        if "oracle" not in per_task:
            continue
        budget = budget_frac * per_task["oracle"] * n_valid
        for sel in selectors:
            parts = part_of.get(sel)
            if not parts or any(p not in per_task for p in parts):
                continue
            c = float(sum(per_task[p] for p in parts))
            out[(env, sel)] = int(max(1, min(n_valid, budget // max(c, 1e-9))))
    return out


# --------------------------------------------------------------------------- driver

def _md(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_table(df, path.with_suffix(".csv.gz"))
    df.to_csv(path.with_suffix(".csv"), index=False)
    try:
        path.with_suffix(".md").write_text(df.to_markdown(index=False))
    except ImportError:  # tabulate missing
        path.with_suffix(".md").write_text(df.to_string(index=False))


def run_analysis(run_root: str | Path, experiments: list[str], phase: str, out: str | Path,
                 rule_path: str | Path | None = None) -> dict:
    protocol = load_protocol()
    data = collect(run_root, experiments, phase)
    out = Path(out)
    tables = out / "tables"
    summary: dict = {"phase": phase, "experiments": experiments, "protocol_status": protocol.get("status")}
    if data["valid"].empty:
        raise FileNotFoundError(f"no validation results under {run_root} for {experiments} / {phase}")
    h1 = protocol["primary"]["h1"]
    metric = h1["metric"]
    primary_split = protocol["design"]["primary_split"] if phase == "final" else "pilot_q50"
    uses = pd.concat([use_scores(data["valid"], protocol, p) for p in protocol["pools"]], ignore_index=True)
    if not uses.empty:
        _md(uses, tables / "use_scores")
    elig = env_eligibility(uses, protocol)
    _md(elig, tables / "h1_env_eligibility")
    summary["h1_env_eligibility"] = elig.to_dict("records")
    h1_envs = set(elig.loc[elig.eligible, "env"])
    all_w, all_out = [], []
    for pool in protocol["pools"]:
        w = pick_weights(data["valid"], protocol, pool)
        if w.empty:
            continue
        all_w.append(w)
        o = selection_outcomes(data["online"], w, metric)
        all_out.append(o)
        cov = covariance_table(data["valid"], protocol, pool)
        if not cov.empty:
            _md(cov, tables / f"c1_covariance__{pool}")
        rows = paired_effects(data["online"], w, h1["offline"], h1["online"])
        if not rows.empty:
            eff = summarise_paired(rows, protocol, holm_split=primary_split if pool == h1["pool"] else None,
                                   holm_envs=h1_envs)
            _md(eff, tables / f"h1_offline_vs_online_pick__{pool}")
            summary[f"h1/{pool}"] = eff.to_dict("records")
        sens = []
        for off in h1.get("sensitivity_offline") or []:
            r2 = paired_effects(data["online"], w, off, h1["online"])
            if not r2.empty:
                sens.append(summarise_paired(r2, protocol).assign(offline=off))
        if sens:
            _md(pd.concat(sens, ignore_index=True), tables / f"h1_sensitivity__{pool}")
    if all_w:
        _md(pd.concat(all_w, ignore_index=True), tables / "pick_weights")
    if all_out and not pd.concat(all_out).empty:
        sel = pd.concat(all_out, ignore_index=True)
        _md(sel, tables / "selection_outcomes")
        agg = sel.groupby(["pool", "env", "split", "selector"])[["selection_regret", "kendall_tau", "expected_loss"]] \
            .agg(["mean", "std", "count"]).reset_index()
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        _md(agg, tables / "selector_comparison")
    if not data["forks"].empty:
        _md(fork_effects(data["forks"], metric), tables / "e3_forks")
    if not data["decomp"].empty:
        _md(decomposition_table(data["decomp"]), tables / "e3_decomposition")
    if not data["cost"].empty:
        _md(data["cost"], tables / "cost_by_part")
    if rule_path and Path(rule_path).exists():
        summary["e5"] = prospective_test(data, protocol, read_json(rule_path), tables)
    write_json(summary, out / "summary.json")
    return summary


def prospective_test(data: dict, protocol: dict, rule: dict, tables: Path) -> dict:
    """E5: the locked rule vs S1-S4 at matched validation compute on the held-out pool / environment."""
    valid, online = data["valid"], data["online"]
    heldout_envs = set(protocol["design"]["heldout_envs"])
    results = []
    for pool in protocol["pools"]:
        sub = pool_members(valid, protocol["pools"][pool]["tag"])
        if sub.empty:
            continue
        held = sub if pool == "olmo2_stages" else sub[sub.env.isin(heldout_envs)]
        if held.empty:
            continue
        n_valid = int(held.groupby(["candidate", "env"]).size().median())
        compare = list(protocol["e5"]["compare_to"]) + ["E5_rule"]
        n_tasks = matched_budget_tasks(data["cost"][data["cost"].candidate.isin(held.candidate.unique())], protocol,
                                       n_valid, compare)
        for env, g in held.groupby("env"):
            sels = {k: protocol["selectors"][k] for k in protocol["e5"]["compare_to"]}
            sels["E5_rule"] = rule_selector(rule, g)
            sels["oracle_online"] = protocol["selectors"]["oracle_online"]
            w = pick_weights(g, protocol, pool, sels, n_tasks)
            o = selection_outcomes(online, w, protocol["primary"]["h1"]["metric"])
            if not o.empty:
                o["n_tasks_matched"] = o.selector.map(lambda s: n_tasks.get((env, s)))
                results.append(o)
    if not results:
        return {"status": "no held-out results yet"}
    res = pd.concat(results, ignore_index=True)
    _md(res, tables / "e5_prospective")
    return {"rows": len(res), "mean_regret": res.groupby("selector").selection_regret.mean().to_dict()}


def save_rule(rule: dict, path: str | Path) -> str:
    from ..utils.hashing import sha256_json

    write_json(rule, path)
    return sha256_json(rule)


def dumps(obj) -> str:  # pragma: no cover - CLI helper
    return json.dumps(obj, indent=2, default=str)
