"""Instrument-quality analyses of the LLM study (workshop revision, exploratory, post hoc).

Everything here is a re-analysis of the per-task files already on disk (`runs/{e2_eval,zoo,heldout}`); no model
is run. It asks how good the offline test is as a measurement instrument:

  A1  reliability (split-half, Spearman-Brown) against validity (rank agreement with online test loss)
  A2  power and minimum detectable effect of the E2 H1 design (seeds x tasks), from its variance components
  A3  sensitivity of the ranking to the choice of instrument (history length, demo NLL, probes, ...)
  A4  adaptive online selection at a budget: uniform, successive halving, LUCB, offline screening
  A5  the covariance gate: how many online validation tasks estimate the sign of kappa - 1 correctly
  A6  excess loss as a function of the test frequency q (exactly linear once picks are fixed)
  A7  headroom of the E5 held-out cells

    python analysis/analyze_instrument.py [--runs runs] [--out tables/instrument]

Writes CSV files (read by make_figures_instrument.py) and LaTeX table bodies, and prints the quoted numbers.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from icrl_misrank.llm import analysis as A  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetuned_pool import analysis_tables, expand, group_rng  # noqa: E402

POOLS = ("e2", "zoo", "olmo3_stages", "olmo2_stages")
ENVS = ("clinic", "faultloc", "text_bandit", "clinic_heldout")
PRIMARY = "test_q50"
THRESHOLD = 0.10
RNG_SEED = 20261018


# --------------------------------------------------------------------------- data

def instruments(env_cols: list[str]) -> dict[str, tuple[str, float, str | None]]:
    """Instrument name -> (column, sign, restrict column). Lower score = better, as in the protocol."""
    lengths = sorted(env_cols, key=lambda c: int(c.rsplit("L", 1)[1]))
    out = {"offline, shortest": (lengths[0], 1.0, None), "offline, middle": (lengths[1], 1.0, None),
           "offline, full length": (lengths[2], 1.0, None), "offline curve (S1)": ("offline_curve", 1.0, None),
           "demo NLL (S2)": ("demo_nll", 1.0, None), "full-info QA (S3)": ("fullinfo_loss", 1.0, None),
           "own-action drop (S5)": ("own_action_drop", 1.0, None),
           "explore after trap (S5)": ("explore_after_trap", 1.0, None),
           "belief entropy (S5)": ("entropy_0", -1.0, None),
           "online pilot (S4)": ("online_terminal_loss", 1.0, "s4_member"),
           "online, all tasks": ("online_terminal_loss", 1.0, None)}
    return out


def build_groups(data: dict, protocol: dict) -> list[dict]:
    """One record per (pool, env, group): candidates, per-task validation frame, test means per split."""
    valid, online = data["valid"], data["online"]
    out = []
    for pool in POOLS:
        cfg = protocol["pools"][pool]
        sub = A.pool_members(valid, cfg["tag"])
        for env, g_env in sub.groupby("env"):
            for group, g in A._groups(g_env, cfg):
                cands = A._order(g, cfg)
                per = {c: x.set_index("task_id").sort_index() for c, x in g.groupby("candidate")}
                ids = per[cands[0]].index
                if len(cands) < 2 or any(not per[c].index.equals(ids) for c in cands):
                    continue
                on = online[(online.env == env) & online.candidate.isin(cands)]
                test = {}
                for split, s in on.groupby("split"):
                    T = A._test_matrix(s, cands, "terminal_loss")
                    reg = s.groupby("task_id").regime.first().reindex(T.index).to_numpy()
                    test[split] = (T[cands].to_numpy(), reg)
                lcols = [c for c in g_env.columns if c.startswith("offline_loss_L") and g_env[c].notna().any()]
                out.append({"pool": pool, "env": env, "group": int(group), "cands": cands, "per": per,
                            "regime": per[cands[0]]["regime"].to_numpy(), "test": test, "lcols": lcols,
                            "label": f"{pool}/{env}" + (f"/s{group}" if pool == "e2" else "")})
    return out


def score_matrix(gr: dict, col: str, sign: float, restrict: str | None) -> np.ndarray:
    """Tasks x candidates matrix of an instrument (NaN outside its restriction)."""
    X = np.column_stack([gr["per"][c][col].to_numpy(float) * sign for c in gr["cands"]])
    if restrict:
        X[~gr["per"][gr["cands"][0]][restrict].to_numpy(bool)] = np.nan
    return X


def kendall(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(stats.kendalltau(a[ok], b[ok])[0])


def spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(a[ok], b[ok])[0])


# --------------------------------------------------------------------------- A1 + A3

def split_half(X: np.ndarray, strata: np.ndarray, rng, reps: int = 400) -> tuple[float, float]:
    """Spearman-Brown corrected split-half rank reliability and the mean Kendall tau between halves."""
    ok_rows = np.isfinite(X).all(axis=1)
    X, strata = X[ok_rows], strata[ok_rows]
    rs, ts = [], []
    for _ in range(reps):
        a = np.zeros(len(X), bool)
        for s in np.unique(strata):
            idx = np.flatnonzero(strata == s)
            a[rng.permutation(idx)[: len(idx) // 2]] = True
        ma, mb = X[a].mean(0), X[~a].mean(0)
        rs.append(spearman(ma, mb))
        ts.append(kendall(ma, mb))
    r = np.nanmean(rs)
    return float(2 * r / (1 + r)) if r > 0 else np.nan, float(np.nanmean(ts))   # Spearman-Brown needs r > 0


def reliability_validity(groups: list[dict], rng) -> pd.DataFrame:
    rows = []
    for gr in groups:
        g_rng = group_rng(rng, gr, "reliability")
        test = gr["test"][PRIMARY][0].mean(0)
        best = test.min()
        for name, (col, sign, restrict) in instruments(gr["lcols"]).items():
            X = score_matrix(gr, col, sign, restrict)
            score = np.nanmean(X, axis=0)
            if not np.isfinite(score).all():
                continue
            rel, tau_half = split_half(X, gr["regime"], g_rng, reps=200 if len(gr["cands"]) > 3 else 100)
            rows.append({"pool": gr["pool"], "env": gr["env"], "group": gr["group"], "label": gr["label"],
                         "instrument": name, "n_candidates": len(gr["cands"]),
                         "reliability_sb": rel, "split_half_tau": tau_half,
                         "validity_tau": kendall(score, test), "validity_rho": spearman(score, test),
                         "plain_regret": float(test[int(np.argmin(score))] - best)})
    return pd.DataFrame(rows)


def instrument_agreement(groups: list[dict]) -> pd.DataFrame:
    """Mean Kendall tau between every pair of instruments (and online test loss), per pool family."""
    rows = []
    for gr in groups:
        scores = {n: np.nanmean(score_matrix(gr, c, s, r), axis=0) for n, (c, s, r) in instruments(gr["lcols"]).items()}
        scores["online test loss"] = gr["test"][PRIMARY][0].mean(0)
        fam = "e2" if gr["pool"] == "e2" else "zoo_and_stages"
        for a in scores:
            for b in scores:
                rows.append({"family": fam, "label": gr["label"], "a": a, "b": b,
                             "tau": 1.0 if a == b else kendall(scores[a], scores[b])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- A2 power

def power_mde(online: pd.DataFrame, weights: pd.DataFrame, protocol: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    h1 = protocol["primary"]["h1"]
    w = weights[weights.pool == "e2"]
    rows = A.paired_effects(online, w, h1["offline"], h1["online"])
    rows = rows[rows.split == PRIMARY]
    comp = []
    for env, g in rows.groupby("env"):
        seed = g.groupby("seed")["diff"]
        m, v, n = seed.mean(), seed.var(ddof=1), seed.size()
        within = float((v / n).mean())
        var_means = float(m.var(ddof=1))
        sig_b2 = max(0.0, var_means - within)
        comp.append({"env": env, "effect": float(m.mean()), "seed_sd": math.sqrt(var_means),
                     "task_sd": float(np.sqrt(v.mean())), "n_tasks": int(n.mean()),
                     "between_seed_sd": math.sqrt(sig_b2), "within_share": within / var_means if var_means else np.nan})
    comp = pd.DataFrame(comp)

    def power(delta, sd, k, alpha):
        if k < 2 or sd <= 0:
            return np.nan
        df = k - 1
        crit = stats.t.ppf(1 - alpha / 2, df)
        nc = delta / (sd / math.sqrt(k))
        p = stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc)
        return float(p) if np.isfinite(p) else 1.0          # nct underflows only when power is ~1

    def mde(sd, k, alpha, target=0.8):
        lo, hi = 0.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if power(mid, sd, k, alpha) < target else (lo, mid)
        return hi

    grid = []
    alpha = float(protocol["statistics"]["alpha"]) / 3          # Holm over three envs: the first test is at alpha/3
    for r in comp.itertuples():
        for k in (3, 4, 5, 6, 8, 10):
            for nt in (150, 300, 600):
                sd = math.sqrt(r.between_seed_sd ** 2 + r.task_sd ** 2 / nt)
                grid.append({"env": r.env, "n_seeds": k, "n_tasks": nt, "sd_seed_mean": sd,
                             "mde_80": mde(sd, k, alpha), "power_at_threshold": power(THRESHOLD, sd, k, alpha),
                             "power_at_observed": power(r.effect, sd, k, alpha)})
    return comp, pd.DataFrame(grid)


# --------------------------------------------------------------------------- A4 adaptive selection

def _pick_uniform(L, budget, rng, cand_idx=None):
    K = L.shape[1]
    idx = np.arange(K) if cand_idx is None else np.asarray(cand_idx)
    n = max(1, budget // len(idx))
    tasks = rng.permutation(L.shape[0])[:n]
    return idx[int(np.argmin(L[np.ix_(tasks, idx)].mean(0)))]


def _pick_sh(L, budget, rng, cand_idx=None):
    """Successive halving with a shared task order: every survivor sees the same next tasks."""
    alive = np.arange(L.shape[1]) if cand_idx is None else np.asarray(cand_idx)
    order = rng.permutation(L.shape[0])
    rounds = max(1, math.ceil(math.log2(len(alive))))
    used = 0
    per_round = budget / rounds
    for _ in range(rounds):
        n_new = max(1, int(per_round // len(alive)))
        used = min(L.shape[0], used + n_new)
        means = L[order[:used]][:, alive].mean(0)
        keep = max(1, math.ceil(len(alive) / 2))
        alive = alive[np.argsort(means, kind="stable")[:keep]]
        if len(alive) == 1:
            break
    return int(alive[0])


def _pick_lucb(L, budget, rng, delta=0.1):
    """Fixed-budget LUCB1 (lower loss is better): sample the empirical best and its strongest challenger."""
    T, K = L.shape
    orders = [rng.permutation(T) for _ in range(K)]
    n = np.ones(K, int)
    s = np.array([L[orders[k][0], k] for k in range(K)])
    spent = K
    while spent + 2 <= budget:
        mean = s / n
        rad = np.sqrt(np.log(4 * K * (spent ** 2) / delta) / (2 * n))
        h = int(np.argmin(mean))
        lcb = mean - rad
        lcb[h] = np.inf
        l_ = int(np.argmin(lcb))
        if mean[h] + rad[h] < lcb[l_]:
            break
        for k in (h, l_):
            if n[k] < T:
                s[k] += L[orders[k][n[k]], k]
                n[k] += 1
                spent += 1
        if n[h] >= T and n[l_] >= T:
            break
    return int(np.argmin(s / n))


def adaptive(groups: list[dict], s1_cost: float, rng, reps: int = 100) -> pd.DataFrame:
    fracs = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
    rows = []
    for gr in groups:
        g_rng = group_rng(rng, gr, "adaptive")
        K = len(gr["cands"])
        L = score_matrix(gr, "online_terminal_loss", 1.0, None)
        test = gr["test"][PRIMARY][0].mean(0)
        best = test.min()
        off = np.nanmean(score_matrix(gr, "offline_curve", 1.0, None), axis=0)
        off_rank = np.argsort(off, kind="stable")
        top_q = off_rank[: max(2, math.ceil(K / 4))]
        top_h = off_rank[: max(2, math.ceil(K / 2))]
        rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "method": "offline only (S1)",
                     "budget": 0.0, "frac_online": 0.0, "cost": s1_cost, "regret": float(test[off_rank[0]] - best)})
        for f in fracs:
            B = max(K, int(round(f * K * L.shape[0])))
            res = {"uniform online": [], "successive halving": [], "LUCB": [],
                   "S1 screen (top quarter) + uniform": [], "S1 screen (top half) + halving": []}
            for _ in range(reps):
                res["uniform online"].append(_pick_uniform(L, B, g_rng))
                res["successive halving"].append(_pick_sh(L, B, g_rng))
                res["LUCB"].append(_pick_lucb(L, B, g_rng))
                res["S1 screen (top quarter) + uniform"].append(_pick_uniform(L, B, g_rng, top_q))
                res["S1 screen (top half) + halving"].append(_pick_sh(L, B, g_rng, top_h))
            for m, picks in res.items():
                screened = m.startswith("S1")
                rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "method": m,
                             "budget": f, "frac_online": B / (K * L.shape[0]),
                             "cost": B / (K * L.shape[0]) + (s1_cost if screened else 0.0),
                             "regret": float(np.mean(test[np.asarray(picks)]) - best)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- A5 covariance gate

def covariance_gate(groups: list[dict], excess: dict, rng, reps: int = 500) -> pd.DataFrame:
    rows = []
    for gr in groups:
        g_rng = group_rng(rng, gr, "gate")
        U = np.nanmean(score_matrix(gr, "offline_curve", 1.0, None), axis=0)
        L = score_matrix(gr, "online_terminal_loss", 1.0, None)
        K = len(gr["cands"])
        if np.var(U) <= 0:
            continue
        kappa_full = 1 - np.cov(U, L.mean(0), ddof=0)[0, 1] / np.var(U)
        top = np.argsort(U, kind="stable")[: min(K, 5)]
        for scope, idx in (("all candidates", np.arange(K)), ("offline top 5", top)):
            if len(idx) < 3:
                continue
            Ui = U[idx]
            if np.var(Ui) <= 0:
                continue
            for n in (5, 10, 20, 40, 75, 150):
                flags = []
                for _ in range(reps if n < L.shape[0] else 1):
                    t = g_rng.choice(L.shape[0], n, replace=False)
                    Lm = L[np.ix_(t, idx)].mean(0)
                    flags.append(1 - np.cov(Ui, Lm, ddof=0)[0, 1] / np.var(Ui) > 1)
                rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "scope": scope, "n_tasks": n,
                             "cost": n * len(idx) / (K * L.shape[0]), "kappa_full": kappa_full,
                             "flag_full": bool(kappa_full > 1), "misranked": bool(excess.get(gr["label"], np.nan) > THRESHOLD),
                             "excess": excess.get(gr["label"], np.nan), "p_flag": float(np.mean(flags))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- A6 + A7

def frequency_curve(groups: list[dict], weights: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Excess(q) = q * D_rare + (1 - q) * D_common for the S1 pick minus the online pick (expected picks)."""
    rows, excess = [], {}
    for gr in groups:
        w = weights[(weights.pool == gr["pool"]) & (weights.env == gr["env"]) & (weights.group == gr["group"])]
        if w.empty:
            continue
        def wv(sel):
            x = w[w.selector == sel].set_index("candidate").reindex(gr["cands"]).w.to_numpy()
            return np.nan_to_num(x)
        d = wv("S1_offline_curve") - wv("oracle_online")
        rare, common, obs = [], [], {}
        for split, (T, reg) in gr["test"].items():
            diff = T @ d
            rare.append(diff[reg == 1])
            common.append(diff[reg == 0])
            obs[split] = (float(diff.mean()), float((reg == 1).mean()))
        dr, dc = float(np.concatenate(rare).mean()), float(np.concatenate(common).mean())
        excess[gr["label"]] = obs[PRIMARY][0]
        rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "group": gr["group"],
                     "delta_rare": dr, "delta_common": dc,
                     **{f"obs_{s}": v[0] for s, v in obs.items()},
                     **{f"pred_{s}": v[1] * dr + (1 - v[1]) * dc for s, v in obs.items()}})
    return pd.DataFrame(rows), excess


def e5_headroom(tables: Path) -> pd.DataFrame:
    e5 = pd.read_csv(tables / "e5_prospective.csv")
    g = e5.pivot_table(index=["pool", "env", "split"], columns="selector", values="selection_regret").reset_index()
    g["max_gain_over_S1"] = g["S1_offline_curve"]
    g["gain_left_vs_online"] = g["S1_offline_curve"] - g["oracle_online"]
    return g


# --------------------------------------------------------------------------- tex

def f2(x, d=2):
    if not np.isfinite(x):
        return "--"
    return (f"$-${abs(x):.{d}f}" if x < 0 else f"{x:.{d}f}")


def tex_relval(rv: pd.DataFrame) -> str:
    keep = ["offline curve (S1)", "demo NLL (S2)", "online pilot (S4)", "online, all tasks"]
    sub = rv[rv.instrument.isin(keep)]
    g = sub.groupby(["pool", "env", "instrument"])[["reliability_sb", "validity_tau"]].mean().reset_index()
    lines = []
    pool_tex = {"e2": "Fine-tuned (3 seeds)", "zoo": "Zoo", "olmo3_stages": "OLMo 3 stages", "olmo2_stages": "OLMo 2 stages"}
    env_tex = {"clinic": "clinic", "faultloc": "faultloc", "text_bandit": "text bandit", "clinic_heldout": "vet clinic"}
    for pool in ("e2", "zoo"):
        for env in ENVS:
            r = g[(g.pool == pool) & (g.env == env)].set_index("instrument")
            if r.empty:
                continue
            cells = [f"{pool_tex[pool]}, {env_tex[env]}"]
            for ins in keep:
                cells += [f2(r.loc[ins, "reliability_sb"]), f2(r.loc[ins, "validity_tau"])] if ins in r.index else ["--", "--"]
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--out", type=Path, default=REPO / "tables/instrument")
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tables = analysis_tables(a.runs, "zoo", "e2_eval", "heldout")
    protocol = A.load_protocol()
    rng = np.random.default_rng(RNG_SEED)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    data = A.collect(a.runs, expand("e2_eval", "zoo", "heldout"), "final")
    weights = pd.read_csv(tables / "pick_weights.csv")
    groups = build_groups(data, protocol)
    print(f"{len(groups)} pool x env groups:", ", ".join(g["label"] for g in groups))

    # A6 first: it also gives each group's observed excess at q = 0.5
    fc, excess = frequency_curve(groups, weights)
    fc.to_csv(a.out / "a6_frequency.csv", index=False)
    print("\nA6  excess(q) = q D_rare + (1-q) D_common; observed vs predicted per split")
    print(fc.round(3).to_string(index=False))

    rv = reliability_validity(groups, rng)
    rv.to_csv(a.out / "a1_reliability_validity.csv", index=False)
    (a.out / "relval.tex").write_text(tex_relval(rv))
    print("\nA1  reliability (Spearman-Brown) vs validity (Kendall tau with online test loss), mean over groups")
    s = rv.assign(fam=np.where(rv.pool == "e2", "e2", "zoo+stages"))
    print(s[s.instrument.isin(["offline curve (S1)", "demo NLL (S2)", "online pilot (S4)", "online, all tasks"])]
          .groupby(["fam", "env", "instrument"])[["reliability_sb", "validity_tau", "plain_regret"]].mean().round(3).to_string())
    print("\n    per-group S1:")
    print(rv[rv.instrument == "offline curve (S1)"][["label", "reliability_sb", "split_half_tau", "validity_tau", "plain_regret"]]
          .round(3).to_string(index=False))

    print("\nA3  validity (Kendall tau with online test loss) of every instrument, mean over groups")
    a3 = rv.assign(fam=np.where(rv.pool == "e2", np.where(rv.env == "faultloc", "e2 faultloc", "e2 other"), "zoo+stages"))
    a3t = a3.groupby(["instrument", "fam"]).validity_tau.mean().unstack()
    a3r = a3.groupby(["instrument", "fam"]).plain_regret.mean().unstack()
    print(a3t.round(2).to_string())
    print("    plain-pick test regret:")
    print(a3r.round(3).to_string())
    a3t.join(a3r, lsuffix="_tau", rsuffix="_regret").to_csv(a.out / "a3_sensitivity.csv")
    agree = instrument_agreement(groups)
    agree.to_csv(a.out / "a3_agreement.csv", index=False)

    comp, grid = power_mde(data["online"], weights, protocol)
    comp.to_csv(a.out / "a2_components.csv", index=False)
    grid.to_csv(a.out / "a2_power.csv", index=False)
    print("\nA2  variance components of the E2 H1 effect (q = 0.5)")
    print(comp.round(4).to_string(index=False))
    print(grid[grid.n_tasks == 150].round(3).to_string(index=False))
    print(grid[(grid.env == "faultloc")].pivot(index="n_seeds", columns="n_tasks", values="mde_80").round(3).to_string())

    cost = pd.read_csv(tables / "cost_by_part.csv")
    cost = cost[cost.pool.isin(["e2", "zoo"])].groupby("part").seconds.sum()
    s1_cost = float(cost["S1"] / cost["oracle"])
    ad = adaptive(groups, s1_cost, rng, reps=a.reps)
    ad.to_csv(a.out / "a4_adaptive.csv", index=False)
    print(f"\nA4  adaptive selection (S1 cost {s1_cost:.2f} of full online); mean test regret")
    n_other = ad.loc[~ad.label.str.startswith("e2/faultloc"), "label"].nunique()
    ad["fam"] = np.where(ad.label.str.startswith("e2/faultloc"), "e2 faultloc", f"other {n_other} groups")
    print(ad.groupby(["fam", "method", "budget"]).regret.mean().unstack("fam").round(3).to_string())

    gate = covariance_gate(groups, excess, rng)
    gate.to_csv(a.out / "a5_gate.csv", index=False)
    print("\nA5  covariance gate: P(flag kappa > 1) by n online validation tasks")
    print(gate.pivot_table(index=["scope", "label"], columns="n_tasks", values="p_flag").round(2).to_string())
    acc = gate.assign(correct=np.where(gate.misranked, gate.p_flag, 1 - gate.p_flag))
    summ = acc.groupby(["scope", "n_tasks", "misranked"]).agg(p_correct=("correct", "mean"), cost=("cost", "mean")).unstack()
    print(summ.round(3).to_string())
    summ.to_csv(a.out / "a5_gate_summary.csv")

    hr = e5_headroom(tables)
    hr.to_csv(a.out / "a7_e5_headroom.csv", index=False)
    print("\nA7  E5 held-out headroom (test regret of S1 = the most any selector could gain)")
    print(hr[["pool", "env", "split", "S1_offline_curve", "oracle_online", "E5_rule", "max_gain_over_S1",
              "gain_left_vs_online"]].round(3).to_string(index=False))
    print(f"    max S1 regret {hr.S1_offline_curve.max():.3f}, mean {hr.S1_offline_curve.mean():.3f}, "
          f"cells above {THRESHOLD}: {(hr.S1_offline_curve > THRESHOLD).sum()} / {len(hr)}")


if __name__ == "__main__":
    main()
