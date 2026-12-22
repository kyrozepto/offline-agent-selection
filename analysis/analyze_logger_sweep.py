"""Evaluate logger changes on validation tasks and fixed test losses.

The fine-tuned pool uses six seeds. The prior swap uses the two reference
priors for each selected checkpoint. See protocol/llm/LOGGER_SWEEP_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_instrument import kendall, split_half  # noqa: E402
from e2_sources import EXTENDED, analysis_tables, e2_dir, expand  # noqa: E402
from icrl_misrank.analysis import stats as S  # noqa: E402
from icrl_misrank.analysis.aggregate import _task_score_columns, pool_pick_weights  # noqa: E402
from icrl_misrank.llm import analysis as A  # noqa: E402

PRIMARY = "test_q50"
THRESHOLD = 0.10
RNG_SEED = 20261105
DPT_BOOT_SEED = 20261009                                   # protocol/protocol.yaml h1_selection_bootstrap.rng_seed
DPT_METHODS = ("dpt", "dpt_episodic", "dpt_learners")
DPT_SEEDS = range(5)
DPT_LOGGERS = ("search", "random", "qlearner", "mix")      # search: the paper's logger
LLM_LOGGERS = ("uniform", "infogain", "greedy", "mix")     # uniform: the paper's logger
ENVS = ("faultloc", "clinic", "text_bandit")
WITHIN_SWEEP_ONLY = {"clinic", "text_bandit"}              # controls failed there (DEVIATIONS.md A1)
SCORES = {"curve": "offline_curve", "full": "offline"}     # DPT keys of aggregate._task_score_columns


# --------------------------------------------------------------------------- Dark Room

def dpt_load(runs: Path) -> tuple[dict, pd.DataFrame]:
    sel, tests = {}, []
    for m in DPT_METHODS:
        for s in DPT_SEEDS:
            d = runs / "core" / f"darkroom__{m}__s{s}" / "eval" / "final"
            st = pd.read_csv(d / "selection_tasks.csv.gz")
            sel[(m, s)] = st[st.split == "valid"].assign(family="darkroom", method=m, seed=s)
            a = pd.read_csv(d / "A.csv.gz")
            tests.append(a[a.split == PRIMARY].assign(method=m, seed=s))
    return sel, pd.concat(tests, ignore_index=True)


def dpt_selection(runs: Path, sel: dict, logger: str) -> pd.DataFrame:
    frames = []
    for (m, s), st in sel.items():
        if logger != "search":
            sw = pd.read_csv(runs / "logger_sweep_dpt" / f"darkroom__{m}__s{s}" / f"{logger}.csv.gz")
            cols = [c for c in sw.columns if c.startswith("offline_loss_")]
            st = st.drop(columns=cols).merge(sw[["checkpoint", "task_id", *cols]], on=["checkpoint", "task_id"],
                                             validate="one_to_one")
        frames.append(st)
    return pd.concat(frames, ignore_index=True)


def dpt_analysis(runs: Path, loggers: tuple[str, ...], score: str, sel: dict, test: pd.DataFrame, rng) -> pd.DataFrame:
    pools = {"darkroom": {"name": "dpt_pool", "methods": list(DPT_METHODS)}}
    key = SCORES[score]
    rows = []
    for logger in loggers:
        g = dpt_selection(runs, sel, logger)
        weights = pool_pick_weights(g, pools, key, "online_curve", n_boot=2000, rng_seed=DPT_BOOT_SEED, stratify="regime")
        for seed, w in weights.groupby("seed"):
            w = w.sort_values(["order", "checkpoint"])
            keys = list(zip(w.method, w.checkpoint))
            t = test[test.seed == seed].pivot_table(index="task_id", columns=["method", "checkpoint"], values="terminal_loss")
            T = t[keys].dropna().to_numpy()
            a, b = T @ w.w_offline.to_numpy(), T @ w.w_online.to_numpy()
            gs = g[g.seed == seed]
            cols = _task_score_columns(gs, key)
            per = {k: x.set_index("task_id").sort_index() for k, x in gs.groupby(["method", "checkpoint"])}
            X = np.column_stack([per[k][cols].mean(axis=1).to_numpy() for k in keys])
            rel, _ = split_half(X, per[keys[0]].regime.to_numpy(), rng, reps=200)
            pick = w[w.offline_pick].iloc[0]
            rows.append({"pool": "darkroom", "env": "darkroom", "group": int(seed), "logger": logger, "score": score,
                         "excess": float((a - b).mean()), "regret": float(a.mean() - T.mean(0).min()),
                         "kendall_tau": kendall(w.offline.to_numpy(), T.mean(0)), "reliability": rel,
                         "pick": f"{pick.method}@{pick.checkpoint:g}"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- fine-tuned LLM pool

def llm_valid(runs: Path, valid: pd.DataFrame) -> pd.DataFrame:
    out = valid.assign(offline_curve__uniform=valid.offline_curve, offline_full__uniform=valid.offline_full)
    for logger in LLM_LOGGERS[1:]:
        frames = []
        for f in sorted((runs / "logger_sweep").glob(f"*/*/final/{logger}.csv.gz")):
            frames.append(pd.read_csv(f)[["task_id", "offline_curve", "offline_full"]]
                          .rename(columns={"offline_curve": f"offline_curve__{logger}", "offline_full": f"offline_full__{logger}"})
                          .assign(candidate=f.parts[-4], env=f.parts[-3]))
        out = out.merge(pd.concat(frames, ignore_index=True), on=["candidate", "env", "task_id"], how="left", validate="one_to_one")
    return out


def llm_analysis(valid: pd.DataFrame, online: pd.DataFrame, protocol: dict, loggers: tuple[str, ...], rng) -> pd.DataFrame:
    cols = {"curve": "offline_curve", "full": "offline_full"}
    selectors = {f"{lg}|{sc}": {"terms": [[f"{col}__{lg}", 1.0]]} for lg in loggers for sc, col in cols.items()}
    selectors["oracle_online"] = protocol["selectors"]["oracle_online"]
    weights = A.pick_weights(valid, protocol, "e2", selectors=selectors)
    outcomes = A.selection_outcomes(online, weights)
    outcomes = outcomes[outcomes.split == PRIMARY].set_index(["env", "group", "selector"])
    sub = A.pool_members(valid, "e2")
    rows = []
    for sel in selectors:
        if sel == "oracle_online":
            continue
        logger, score = sel.split("|")
        eff = A.paired_effects(online, weights, sel, "oracle_online")
        eff = eff[eff.split == PRIMARY].groupby(["env", "seed"])["diff"].mean()
        for (env, group), excess in eff.items():
            g = sub[(sub.env == env) & (sub.seed == group)]
            cands = list(weights[(weights.env == env) & (weights.group == group) & (weights.selector == sel)].sort_values("order").candidate)
            per = {c: x.set_index("task_id").sort_index() for c, x in g.groupby("candidate")}
            X = np.column_stack([per[c][f"{cols[score]}__{logger}"].to_numpy(float) for c in cands])
            rel, _ = split_half(X, per[cands[0]].regime.to_numpy(), rng, reps=200)
            o = outcomes.loc[(env, group, sel)]
            rows.append({"pool": "e2", "env": env, "group": int(group), "logger": logger, "score": score,
                         "excess": float(excess), "regret": float(o.selection_regret), "kendall_tau": float(o.kendall_tau),
                         "reliability": rel, "pick": o.plain_pick})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- summaries and the fixed reading rule

def summarise(per_group: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pool, env, logger, score), g in per_group.groupby(["pool", "env", "logger", "score"], sort=False):
        ci = S.seed_interval(g.excess.to_numpy(), 0.95)
        picks = g.pick.str.replace(r"__s\d", "", regex=True).value_counts()
        rows.append({"pool": pool, "env": env, "logger": logger, "score": score, "n_groups": ci["n_seeds"],
                     "excess": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "groups_above": int((g.excess >= THRESHOLD).sum()),
                     "regret": g.regret.mean(), "kendall_tau": g.kendall_tau.mean(), "reliability": g.reliability.mean(),
                     "picks": "; ".join(f"{k} x{v}" for k, v in picks.items()),
                     "within_sweep_only": env in WITHIN_SWEEP_ONLY})
    return pd.DataFrame(rows)


def logger_disagreement(per_group: pd.DataFrame) -> pd.DataFrame:
    """Do the loggers name different picks, and does at least one logger's pick then fail? Exploratory, added after the sweep.

    Primary score. The uniform logger is left out for clinic and text_bandit, where its control failed.
    """
    p = per_group[(per_group.score == "curve") & ~(per_group.env.isin(WITHIN_SWEEP_ONLY) & (per_group.logger == "uniform"))]
    rows = []
    for (env, group), g in p.groupby(["env", "group"], sort=False):
        counts = g.pick.value_counts()
        majority = counts.index[0] if counts.iloc[0] > len(g) / 2 else None
        rows.append({"env": env, "group": int(group), "n_loggers": len(g), "n_picks": g.pick.nunique(),
                     "disagree": g.pick.nunique() > 1, "max_excess": g.excess.max(), "min_excess": g.excess.min(),
                     "any_logger_fails": g.excess.max() >= THRESHOLD,
                     "majority_excess": g[g.pick == majority].excess.iloc[0] if majority else np.nan})
    return pd.DataFrame(rows)


def reading(summary: pd.DataFrame) -> list[str]:
    out = []
    for env, base, loggers in (("darkroom", "search", DPT_LOGGERS[1:]), ("faultloc", "uniform", LLM_LOGGERS[1:])):
        s = summary[(summary.env == env) & (summary.score == "curve")].set_index("logger")
        below = [lg for lg in loggers if s.loc[lg, "excess"] < THRESHOLD]
        vals = ", ".join(f"{lg} {s.loc[lg, 'excess']:.3f}" for lg in (base, *loggers))
        out.append(f"{env}: excess {vals}. " + ("Excess >= 0.10 under every other logger: supports omitted collection."
                                                 if not below else f"Excess < 0.10 under {', '.join(below)}: the failure depends on the supplied-history distribution for that logger."))
    return out


# --------------------------------------------------------------------------- reference-prior swap (protocol section 2)

def swap_qtrain(runs: Path, tables: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pw = pd.read_csv(tables / "pick_weights.csv")
    pw = pw[(pw.pool == "e2") & pw.plain_pick & pw.selector.isin(["S1_offline_curve", "oracle_online"])]
    rows = []
    for r in pw.itertuples():
        d0 = e2_dir(runs, r.candidate) / r.env / "final"
        dep, tr = pd.read_csv(d0 / "decomp.csv.gz"), pd.read_csv(d0 / "decomp_qtrain.csv.gz")
        ident = float((tr.L_mm - (tr.L_oo + tr.missing_evidence + tr.misused_evidence)).abs().max())
        same = float(np.abs(tr.set_index("task_id").L_mm - dep.set_index("task_id").L_mm).max())
        rows.append({"env": r.env, "seed": r.group, "candidate": r.candidate, "role": "offline" if r.selector.startswith("S1") else "online",
                     "L_mm": tr.L_mm.mean(), "missing_deploy": dep.missing_evidence.mean(), "misread_deploy": dep.misused_evidence.mean(),
                     "L_oo_deploy": dep.L_oo.mean(), "missing_train": tr.missing_evidence.mean(), "misread_train": tr.misused_evidence.mean(),
                     "L_oo_train": tr.L_oo.mean(), "identity_max_abs": ident, "L_mm_max_diff": same})
    per = pd.DataFrame(rows)
    per["misread_gt_missing_train"] = per.misread_train > per.missing_train
    summ = per.groupby(["env", "role"]).agg(n=("seed", "size"), L_mm=("L_mm", "mean"), missing_deploy=("missing_deploy", "mean"),
                                            misread_deploy=("misread_deploy", "mean"), L_oo_deploy=("L_oo_deploy", "mean"),
                                            missing_train=("missing_train", "mean"), misread_train=("misread_train", "mean"),
                                            L_oo_train=("L_oo_train", "mean"), n_misread_gt_missing=("misread_gt_missing_train", "sum"),
                                            identity_max_abs=("identity_max_abs", "max"), L_mm_max_diff=("L_mm_max_diff", "max")).reset_index()
    return per, summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--out", type=Path, default=REPO / "tables" / ("logger_sweep_e2ext" if EXTENDED else "logger_sweep"))
    ap.add_argument("--baseline-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 90)
    rng = np.random.default_rng(RNG_SEED)
    protocol = A.load_protocol()
    tables = analysis_tables(a.runs, "e2_eval", "zoo")

    sel, test = dpt_load(a.runs)
    data = A.collect(a.runs, expand("e2_eval"), "final")
    online = data["online"]
    if a.baseline_only:
        d = dpt_analysis(a.runs, ("search",), "curve", sel, test, rng)
        print(f"Dark Room, search logger: excess {d.excess.mean():.4f} (paper 0.508); per seed {np.round(d.excess.to_numpy(), 4)}")
        valid = llm_valid(a.runs, data["valid"])
        e = llm_analysis(valid, online, protocol, ("uniform",), rng)
        for env, g in e[e.score == "curve"].groupby("env"):
            print(f"{env}, uniform logger: excess {g.excess.mean():.4f}; per seed {np.round(g.excess.to_numpy(), 4)}")
        print("paper: faultloc 0.268, clinic 0.043, text_bandit 0.074")
        return

    dpt = pd.concat([dpt_analysis(a.runs, DPT_LOGGERS, sc, sel, test, rng) for sc in SCORES], ignore_index=True)
    valid = llm_valid(a.runs, data["valid"])
    llm = llm_analysis(valid, online, protocol, LLM_LOGGERS, rng)
    per = pd.concat([dpt, llm], ignore_index=True)
    per.to_csv(a.out / "per_group.csv", index=False)
    summary = summarise(per)
    summary.to_csv(a.out / "summary.csv", index=False)
    print("LOGGER SWEEP  q = 0.5; excess = test loss of the logger's pick minus the online pick's; t interval over seeds")
    print(summary.round(3).to_string(index=False))
    print("\nFIXED READING RULE (0.10, primary score)")
    print("\n".join(reading(summary)))
    print("\nPER GROUP, primary score, Dark Room and faultloc")
    print(per[(per.score == "curve") & per.env.isin(["darkroom", "faultloc"])].round(3).to_string(index=False))

    dis = logger_disagreement(per)
    dis.to_csv(a.out / "disagreement.csv", index=False)
    print("\nLOGGER DISAGREEMENT  (exploratory) picks differ across loggers; any_logger_fails: some logger's excess >= 0.10")
    print(dis.round(3).to_string(index=False))
    print(f"groups {len(dis)}, disagree {int(dis.disagree.sum())}, disagree and a logger fails "
          f"{int((dis.disagree & dis.any_logger_fails).sum())}, agree and a logger fails {int((~dis.disagree & dis.any_logger_fails).sum())}")

    sw, sws = swap_qtrain(a.runs, tables)
    sw.to_csv(a.out / "swap_qtrain_per_pick.csv", index=False)
    sws.to_csv(a.out / "swap_qtrain.csv", index=False)
    print("\nSWAP AT THE TRAINING PRIOR  plain picks, mean over seeds; both Bayes oracles at q = 0.05")
    print(sws.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
