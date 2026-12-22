"""Near-tie abstention re-analysis (exploratory, post hoc, CPU only, no model is run). 2026-11-17 review.

Question: is each selection failure only an offline near-tie? Rule and outputs were fixed in this docstring before
any output of this script was read.

Rule (fixed in advance). For one group (a candidate pool in one environment and seed) with offline validation matrix
X (tasks x candidates), the offline pick is i* = argmin of the column means. Draw B = 2000 bootstrap resamples of the
validation tasks (stratified by regime or theme where the setting has strata). For each rival j, p_j is the share of
draws with mean X_j <= mean X_i*. The offline tie set is S = {i*} + {j : p_j >= 0.05} (one-sided 5%, no
multiplicity correction, so the rule abstains readily). The selector abstains if |S| > 1.

Reported per group, with picks made on the full validation split and losses on the primary test split:
  excess        test loss of i* minus the online pick (argmin of online validation loss), paired by task
  abstain       |S| > 1
  tie_best      the smallest excess over members of S (ties broken in favour of the online test loss: optimistic)
  tie_mean      the mean excess over members of S (a uniform draw from S)
  online_in_S   whether the online pick is itself in S, i.e. the offline test cannot separate the two picks
  p_pair        share of draws in which the online pick scores at least as well offline as i*
A failure survives the near-tie objection if the group does not abstain and its excess is at least 0.10, and more
strongly if tie_best is at least 0.10 (every candidate the offline test cannot separate from its pick fails).

Settings: Dark Room and bandit DPT (5 seeds x 9 candidates, curve scores, online curve selector, test_q50 terminal
loss), fine-tuned text pool (3 environments x 6 seeds x 12 candidates), open-model pool (15 models, 3 environments),
BoxingGym (3 eligible environments, log-error ratio, 30 validation and 60 test tasks), DiscoveryWorld (each offline
history type, 12 candidates, progress loss, 80 validation and 80 test tasks).

    python analysis/analyze_abstention.py

Writes tables/abstention/{groups,summary}.csv and tables/abstention_log.txt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from finetuned_pool import e2_candidate_dirs  # noqa: E402

RUNS = REPO / "runs"
OUT = REPO / "tables" / "abstention"
LOG = REPO / "tables" / "abstention_log.txt"
B, ALPHA, THRESHOLD, SEED = 2000, 0.05, 0.10, 20261117
TEXT_ENVS = ("faultloc", "clinic", "text_bandit")
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


def draws(n: int, strata: np.ndarray | None, rng) -> np.ndarray:
    """B x n index matrix of bootstrap resamples, stratified when strata are given."""
    if strata is None:
        return rng.integers(0, n, (B, n))
    parts = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    return np.concatenate([g[rng.integers(0, len(g), (B, len(g)))] for g in parts], axis=1)


def assess(X: np.ndarray, Lv: np.ndarray, Lt: np.ndarray, strata, rng, names: list[str]) -> dict:
    """X, Lv: validation offline and online losses (tasks x K); Lt: test online losses (tasks x K)."""
    i_off, i_on = int(np.argmin(X.mean(0))), int(np.argmin(Lv.mean(0)))
    idx = draws(len(X), strata, rng)
    M = X[idx].mean(1)                                      # B x K bootstrap means
    p = (M <= M[:, [i_off]]).mean(0)
    p[i_off] = 1.0
    S = np.flatnonzero(p >= ALPHA)
    t = Lt.mean(0)
    exc = t - t[i_on]
    return {"K": X.shape[1], "offline_pick": names[i_off], "online_pick": names[i_on], "same_pick": i_off == i_on,
            "excess": float(exc[i_off]), "abstain": len(S) > 1, "tie_size": len(S),
            "tie_set": ";".join(names[j] for j in S), "tie_best": float(exc[S].min()), "tie_mean": float(exc[S].mean()),
            "online_in_S": bool(i_on in S), "p_pair": float(p[i_on]) if i_on != i_off else 1.0}


# --------------------------------------------------------------------------- loaders: each yields (X, Lv, Lt, strata, names)

def dpt_groups(fam: str):
    methods = {"darkroom": ("dpt", "dpt_episodic", "dpt_learners"), "bandit": ("dpt", "dpt_random", "dpt_learners")}[fam]
    for seed in range(5):
        V, T = [], []
        for m in methods:
            d = RUNS / "core" / f"{fam}__{m}__s{seed}" / "eval" / "final"
            st = pd.read_csv(d / "selection_tasks.csv.gz")
            st = st[st.split == "valid"].assign(cand=lambda x, m=m: m + "@" + x.checkpoint.map("{:g}".format))
            off = [c for c in st.columns if c.startswith("offline_loss_") and st[c].notna().any()]
            on = [c for c in st.columns if c.startswith("online_loss_at_") and st[c].notna().any()]
            V.append(st.assign(off=st[off].mean(1), on=st[on].mean(1))[["cand", "task_id", "regime", "off", "on"]])
            a = pd.read_csv(d / "A.csv.gz")
            a = a[a.split == "test_q50"].assign(cand=lambda x, m=m: m + "@" + x.checkpoint.map("{:g}".format))
            T.append(a[["cand", "task_id", "terminal_loss"]])
        V, T = pd.concat(V), pd.concat(T)
        X = V.pivot(index="task_id", columns="cand", values="off")
        names = list(X.columns)
        Lv = V.pivot(index="task_id", columns="cand", values="on")[names]
        reg = V.drop_duplicates("task_id").set_index("task_id").regime.reindex(X.index).to_numpy()
        Lt = T.pivot(index="task_id", columns="cand", values="terminal_loss")[names].dropna()
        yield f"s{seed}", X.to_numpy(), Lv.to_numpy(), Lt.to_numpy(), reg, names


def text_groups(env: str, pool: str):
    groups: dict[str, list[tuple[str, Path]]] = {}
    if pool == "ft":
        for d in e2_candidate_dirs(RUNS):
            f = d / env / "final"
            if (f / "valid.csv.gz").exists():
                groups.setdefault("s" + d.name.split("__s")[1].split("-")[0], []).append((d.name, f))
    else:
        for d in sorted((RUNS / "zoo").iterdir()):
            f = d / env / "final"
            if (f / "valid.csv.gz").exists():
                groups.setdefault("open", []).append((d.name, f))
    for g, members in groups.items():
        V, T = [], []
        for name, f in members:
            v = pd.read_csv(f / "valid.csv.gz")
            V.append(v.assign(cand=name)[["cand", "task_id", "regime", "offline_curve", "online_terminal_loss"]])
            t = pd.read_csv(f / "online_test_q50.csv.gz")
            T.append(t.assign(cand=name)[["cand", "task_id", "terminal_loss"]])
        V, T = pd.concat(V), pd.concat(T)
        X = V.pivot(index="task_id", columns="cand", values="offline_curve")
        names = list(X.columns)
        Lv = V.pivot(index="task_id", columns="cand", values="online_terminal_loss")[names]
        reg = V.drop_duplicates("task_id").set_index("task_id").regime.reindex(X.index).to_numpy()
        Lt = T.pivot(index="task_id", columns="cand", values="terminal_loss")[names]
        assert not X.isna().any().any() and not Lt.isna().any().any(), (env, g)
        yield g, X.to_numpy(), Lv.to_numpy(), Lt.to_numpy(), reg, names


def boxing_groups():
    from icrl_misrank.boxing import analysis as BA
    root = RUNS / "boxing" / "zoo"
    elig = json.loads((root / "eligibility.json").read_text())
    tv = pd.read_csv(root / "analysis" / "tasks_valid.csv")
    tt = pd.read_csv(root / "analysis" / "tasks_test.csv")
    for env, info in elig["envs"].items():
        if not info["eligible"]:
            continue
        c = info["candidates"]
        yield env, BA.matrix(tv, env, c, "e_offline"), BA.matrix(tv, env, c, "e_online"), BA.matrix(tt, env, c, "e_online"), None, c


def dw_groups():
    from icrl_misrank.dw import analysis as DA
    root = RUNS / "dw" / "main"
    pk = json.loads((root / "picks.json").read_text(encoding="utf-8"))
    lock = DA.read_lock()
    cands = pk["candidates"]
    vt, tt = DA.expected_tasks("valid", lock["n_tasks"]), DA.expected_tasks("test", lock["n_tasks"])
    von, voff = DA.read(root, "online", "valid"), DA.read(root, "offline", "valid")
    Lv = DA.matrix(DA.with_loss(von, pk["primary"]), "loss", cands, vt)
    Xv = DA.offline_matrices(voff, cands, vt)
    Lt = DA.matrix(DA.with_loss(DA.read(root, "online", "test"), pk["primary"]), "loss", cands, tt).to_numpy()
    rows = DA.complete_rows(Lv, *Xv.values())
    theme = rows.get_level_values("theme").to_numpy()
    for g, X in Xv.items():
        if g == "none":
            continue
        yield g, X.loc[rows].to_numpy(), Lv.loc[rows].to_numpy(), Lt, theme, cands


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = []
    settings = [("DPT", "darkroom", lambda: dpt_groups("darkroom")), ("DPT", "bandit", lambda: dpt_groups("bandit"))]
    settings += [("FT", e, lambda e=e: text_groups(e, "ft")) for e in TEXT_ENVS]
    settings += [("open", e, lambda e=e: text_groups(e, "open")) for e in TEXT_ENVS]
    settings += [("BoxingGym", "boxing", boxing_groups), ("DW", "dw", dw_groups)]
    for pool, env, fn in settings:
        for g, X, Lv, Lt, strata, names in fn():
            r = assess(np.asarray(X, float), np.asarray(Lv, float), np.asarray(Lt, float), strata, rng, list(names))
            out.append({"pool": pool, "env": env if pool not in ("BoxingGym", "DW") else g,
                        "group": g if pool not in ("BoxingGym", "DW") else "-", **r})
    d = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "groups.csv", index=False)
    d["fails"] = d.excess >= THRESHOLD
    d["survives"] = d.fails & ~d.abstain
    d["tie_fails"] = d.tie_best >= THRESHOLD
    s = d.groupby(["pool", "env"], sort=False).agg(
        groups=("excess", "size"), excess=("excess", "mean"), failing=("fails", "sum"), abstain=("abstain", "sum"),
        survive=("survives", "sum"), tie_best=("tie_best", "mean"), tie_mean=("tie_mean", "mean"),
        tie_fails=("tie_fails", "sum"), online_in_S=("online_in_S", "sum"), tie_size=("tie_size", "mean")).reset_index()
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    say("Near-tie abstention (rule fixed in the docstring before any output was read)\n")
    say(s.round(3).to_string(index=False))
    say("\nPer group (failing groups, excess >= 0.10):")
    say(d[d.fails][["pool", "env", "group", "offline_pick", "online_pick", "excess", "abstain", "tie_size",
                    "tie_best", "tie_mean", "online_in_S", "p_pair"]].round(3).to_string(index=False))
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
