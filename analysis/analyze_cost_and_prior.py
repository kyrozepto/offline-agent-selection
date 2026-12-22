"""Analyses added in response to the 2026-10-24 review (exploratory, post hoc, CPU only, no model is run).

  fig2a   Figure 2a numbers: validation U, L, D of each Dark Room seed's own offline and online picks
  prior   reference-prior sensitivity of the exact-Bayes swap (LLM pools) and the use score with the
          deployment-prior Bayes reference
  cost    adaptive online selection replayed with each candidate's measured cost (GPU seconds, tokens,
          model loads and sequential rounds) instead of an aggregate cost per task, for the LLM pools and BoxingGym

    python analysis/analyze_cost_and_prior.py [--dpt DIR] [--runs runs] [--out tables/cost_and_prior]

--dpt is a directory with <family>__<method>__s<seed>/selection_tasks.csv.gz (as for verify_dpt.py); without it
fig2a is skipped. Prints every number quoted in the paper and writes CSV files to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_instrument as AI  # noqa: E402
from icrl_misrank.llm import analysis as A  # noqa: E402
from finetuned_pool import E2_EXPERIMENTS, analysis_tables, expand, group_rng  # noqa: E402

RNG_SEED = 20261024
Q_TRAIN = 0.05


# --------------------------------------------------------------------------- fig2a

def fig2a(root: Path) -> pd.DataFrame:
    cols = ["offline_loss_E1", "offline_loss_E3", "offline_loss_E10"]
    rows = []
    for seed in range(5):
        val = []
        for d in sorted(root.glob(f"darkroom__*__s{seed}")):
            method = d.name.split("__")[1]
            if method not in ("dpt", "dpt_episodic", "dpt_learners"):
                continue
            st = pd.read_csv(d / "selection_tasks.csv.gz")
            st = st[st.split == "valid"]
            for ck, g in st.groupby("checkpoint"):
                val.append({"cand": f"{method}@{ck}", "U": g[cols].mean(axis=1).mean(),
                            "L": g.online_terminal_loss.mean()})
        val = pd.DataFrame(val).set_index("cand")
        off, on = val.U.idxmin(), val.L.idxmin()
        rows.append({"seed": seed, "offline_pick": off, "online_pick": on,
                     "U_off": val.U[off], "L_off": val.L[off], "U_on": val.U[on], "L_on": val.L[on]})
    r = pd.DataFrame(rows)
    r["D_off"], r["D_on"] = r.L_off - r.U_off, r.L_on - r.U_on
    return r


def dpt_pool_terminal(root: Path) -> pd.DataFrame:
    """Seed-averaged validation U (offline curve) and L (online terminal loss) of every DPT pool candidate, the
    inputs of the pool-level kappa in the appendix figure (the original DPT table averages online loss over
    budgets of 1/3/10 episodes or 16/64/128 pulls instead)."""
    off = {"darkroom": ["offline_loss_E1", "offline_loss_E3", "offline_loss_E10"],
           "bandit": ["offline_loss_L16", "offline_loss_L64", "offline_loss_L128"]}
    pool = {"darkroom": ("dpt", "dpt_episodic", "dpt_learners"), "bandit": ("dpt", "dpt_random", "dpt_learners")}
    rows = []
    for fam in off:
        for d in sorted(root.glob(f"{fam}__*__s*")):
            method = d.name.split("__")[1]
            if method not in pool[fam]:
                continue
            st = pd.read_csv(d / "selection_tasks.csv.gz")
            st = st[st.split == "valid"]
            for ck, g in st.groupby("checkpoint"):
                rows.append({"family": fam, "method": method, "checkpoint": ck, "seed": d.name.rsplit("s", 1)[1],
                             "offline": g[off[fam]].mean(axis=1).mean(), "online": g.online_terminal_loss.mean()})
    r = pd.DataFrame(rows)
    return r.groupby(["family", "method", "checkpoint"])[["offline", "online"]].mean().reset_index()


# --------------------------------------------------------------------------- prior sensitivity

def _family(env: str):
    from icrl_misrank.llm.config import compose_llm
    return compose_llm(env)["family"]


def _bayes_pair(env: str, split: str, q_prior: float) -> np.ndarray:
    """Per-task loss of the info-gain Bayes collector + MAP reader, both at prior q_prior (CPU, no model)."""
    from icrl_misrank.llm import rollout as R
    from icrl_misrank.llm.agents import BayesAgent
    from icrl_misrank.tasks.manifests import load_tasks
    tasks = load_tasks(_family(env), split)
    runner = R.Runner(tasks)
    st = runner.run(runner.new_state(), BayesAgent(q_prior, "infogain"), tasks.budget, "D/oracle")
    return pd.Series(tasks.bayes_loss(q_prior, st.counts), index=list(tasks.task_ids))


def _logger_bayes(env: str, split: str = "valid") -> dict:
    """Bayes loss on the full-length uniform-logger histories of S1 at the training and deployment priors."""
    from icrl_misrank.llm import rollout as R
    from icrl_misrank.tasks.manifests import load_tasks
    tasks = load_tasks(_family(env), split)
    runner = R.Runner(tasks)
    acts = R.logger_actions(tasks, tasks.budget)
    st = runner.new_state()
    while st.t < tasks.budget:
        runner.execute(st, acts[:, st.t], True)
    q = float(np.unique(R.task_q(tasks))[0])
    zero = np.zeros_like(st.counts)
    return {"q": q, "B_train": float(tasks.bayes_loss(Q_TRAIN, st.counts).mean()),
            "B_deploy": float(tasks.bayes_loss(q, st.counts).mean()),
            "L0_train": float(tasks.bayes_loss(Q_TRAIN, zero).mean()), "L0_deploy": float(tasks.bayes_loss(q, zero).mean())}


def prior_sensitivity(runs: Path, tables: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pw = pd.read_csv(tables / "pick_weights.csv")
    plain = pw[pw.plain_pick & (pw.pool == "e2")]
    role = {}
    for r in plain.itertuples():
        if r.selector == "S1_offline_curve":
            role.setdefault((r.env, r.candidate), set()).add("offline pick")
        elif r.selector.startswith("oracle") or r.selector.startswith("S0"):
            role.setdefault((r.env, r.candidate), set()).add("online pick")
    rows, oo_cache = [], {}
    e2_files = [f for e in E2_EXPERIMENTS for f in (runs / e).glob("*/*/final/decomp.csv.gz")]
    for f in sorted(e2_files) + sorted((runs / "zoo").glob("*/*/final/decomp.csv.gz")):
        cand, env = f.parts[-4], f.parts[-3]
        pool = "e2" if f.parts[-5] in E2_EXPERIMENTS else "zoo"
        d = pd.read_csv(f).set_index("task_id")
        o = pd.read_csv(f.parent / "online_test_q50.csv.gz").set_index("task_id").loc[d.index]
        assert np.allclose(d.L_mm, o.terminal_loss) and np.allclose(d.L_mo, o.bayes_loss)
        if env not in oo_cache:
            oo_cache[env] = {"deploy": _bayes_pair(env, "test_q50", 0.5), "train": _bayes_pair(env, "test_q50", Q_TRAIN)}
        oo_d, oo_t = oo_cache[env]["deploy"].loc[d.index], oo_cache[env]["train"].loc[d.index]
        assert np.allclose(oo_d, d.L_oo), f"CPU Bayes pair does not reproduce L_oo for {cand} {env}"
        ident = np.abs(d.L_mm - (d.L_oo + d.missing_evidence + d.misused_evidence)).max()
        rows.append({"pool": pool, "env": env, "candidate": cand,
                     "role": ",".join(sorted(role.get((env, cand), {"decomposed"}))),
                     "L_mm": d.L_mm.mean(), "L_mo": d.L_mo.mean(), "L_om": d.L_om.mean(), "L_oo": d.L_oo.mean(),
                     "missing": d.missing_evidence.mean(), "misused": d.misused_evidence.mean(),
                     "identity_max_abs": ident,
                     "L_mo_train": o.bayes_loss_qtrain.mean(), "L_oo_train": oo_t.mean(),
                     "misread_own_deploy": (d.L_mm - d.L_mo).mean(),
                     "misread_own_train": (o.terminal_loss - o.bayes_loss_qtrain).mean(),
                     "prior_gap": (o.bayes_loss_qtrain - d.L_mo).mean()})
    sens = pd.DataFrame(rows)

    use = pd.read_csv(tables / "use_scores.csv")
    refs = {env: _logger_bayes(env) for env in sorted(use.env.unique()) if env != "clinic_heldout"}
    refs["clinic_heldout"] = _logger_bayes("clinic_heldout")
    use["bayes_deploy"] = use.env.map(lambda e: refs[e]["B_deploy"])
    use["L0_deploy"] = use.env.map(lambda e: refs[e]["L0_deploy"])
    assert np.allclose(use.bayes_loss, use.env.map(lambda e: refs[e]["B_train"])), "training-prior reference mismatch"
    use["use_deploy"] = (use.L0_deploy - use.loss) / (use.L0_deploy - use.bayes_deploy)
    best = (use.groupby(["pool", "env", "group"])[["use_score", "use_deploy"]].max()
            .groupby(["pool", "env"]).mean().reset_index())
    return sens, use, best


# --------------------------------------------------------------------------- candidate-specific cost

def llm_costs(runs: Path) -> dict:
    """(candidate, env) -> per-task GPU seconds and prompt tokens of online play, and total S1 seconds and tokens.

    Model-load time is not recorded separately (the ledger's job wall time and the per-part seconds overlap), so
    latency is summarised by the number of model loads and sequential rounds, not by an estimated wall clock."""
    out = {}
    for f in ([f for e in E2_EXPERIMENTS for f in (runs / e).glob("*/*/final/cost.json")]
              + list((runs / "zoo").glob("*/*/final/cost.json"))):
        cand, env = f.parts[-4], f.parts[-3]
        c = json.loads(f.read_text())
        n = 150.0
        out[(cand, env)] = {"sec": c["oracle"]["seconds"] / n, "tok": c["oracle"]["prompt_tokens"] / n,
                            "s1_sec": c["S1"]["seconds"], "s1_tok": c["S1"]["prompt_tokens"]}
    return out


def _sh_counts(L, budget, rng):
    """Successive halving as in analyze_instrument._pick_sh, returning the pick, per-candidate task counts and
    the survivors of each round (each survivor is one model load per round when weights cannot stay resident)."""
    K = L.shape[1]
    alive = np.arange(K)
    order = rng.permutation(L.shape[0])
    rounds = max(1, math.ceil(math.log2(K)))
    used, per_round = 0, budget / rounds
    n = np.zeros(K, int)
    loads = 0
    for _ in range(rounds):
        n_new = max(1, int(per_round // len(alive)))
        new_used = min(L.shape[0], used + n_new)
        n[alive] = new_used
        loads += len(alive)
        used = new_used
        means = L[order[:used]][:, alive].mean(0)
        alive = alive[np.argsort(means, kind="stable")[:max(1, math.ceil(len(alive) / 2))]]
        if len(alive) == 1:
            break
    return int(alive[0]), n, loads


def _uniform_counts(L, budget, rng):
    K = L.shape[1]
    m = max(1, budget // K)
    tasks = rng.permutation(L.shape[0])[:m]
    return int(np.argmin(L[tasks].mean(0))), np.full(K, m), K


def cost_replay(groups, costs, rng, reps=100) -> pd.DataFrame:
    rows = []
    for gr in groups:
        if gr["pool"] not in ("e2", "zoo"):
            continue
        g_rng = group_rng(rng, gr, "cost_replay")
        cands, K = gr["cands"], len(gr["cands"])
        try:
            c = [costs[(x, gr["env"])] for x in cands]
        except KeyError:
            continue
        sec, tok = np.array([x["sec"] for x in c]), np.array([x["tok"] for x in c])
        L = AI.score_matrix(gr, "online_terminal_loss", 1.0, None)
        T = L.shape[0]
        test = gr["test"][AI.PRIMARY][0].mean(0)
        best = test.min()
        full_sec, full_tok = float((T * sec).sum()), float((T * tok).sum())
        off = np.nanmean(AI.score_matrix(gr, "offline_curve", 1.0, None), axis=0)
        s1_sec, s1_tok = sum(x["s1_sec"] for x in c), sum(x["s1_tok"] for x in c)
        rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "method": "offline only (S1)",
                     "budget": 0.0, "regret": float(test[int(np.argmin(off))] - best),
                     "gpu": s1_sec / full_sec, "tokens": s1_tok / full_tok,
                     "loads": K, "rounds": 1})
        for frac in (0.05, 0.1, 0.2, 0.3, 0.5):
            B = max(K, int(round(frac * K * T)))
            for name, fn in (("uniform online", _uniform_counts), ("successive halving", _sh_counts)):
                reg, g, t, ld = [], [], [], []
                for _ in range(reps):
                    pick, n, loads = fn(L, B, g_rng)
                    reg.append(test[pick] - best)
                    g.append((n * sec).sum() / full_sec)
                    t.append((n * tok).sum() / full_tok)
                    ld.append(loads)
                rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "method": name, "budget": frac,
                             "regret": float(np.mean(reg)), "gpu": float(np.mean(g)), "tokens": float(np.mean(t)),
                             "loads": float(np.mean(ld)),
                             "rounds": 1 if name.startswith("uniform") else math.ceil(math.log2(K))})
    return pd.DataFrame(rows)


def boxing_cost_replay(root: Path, rng, reps=1000) -> pd.DataFrame:
    """BoxingGym: the same replay with each model's measured tokens per validation task."""
    res = json.loads((root / "analysis" / "results.json").read_text())
    elig = json.loads((root / "eligibility.json").read_text())
    tv = pd.read_csv(root / "analysis" / "tasks_valid.csv")
    tt = pd.read_csv(root / "analysis" / "tasks_test.csv")
    rows = []
    for env in res["eligible"]:
        cands = elig["envs"][env]["candidates"]
        v = tv[(tv.env == env) & tv.candidate.isin(cands)]
        Lf = v.pivot(index="seed", columns="candidate", values="e_online")[cands]
        tokf = v.pivot(index="seed", columns="candidate", values="tokens_online")[cands]
        offtok = v.pivot(index="seed", columns="candidate", values="tokens_offline")[cands]
        L, tok = Lf.to_numpy(), tokf.to_numpy()
        test = tt[(tt.env == env) & tt.candidate.isin(cands)].groupby("candidate").e_online.mean()[cands].to_numpy()
        best = test.min()
        full = float(np.nansum(tok))
        s1 = res["envs"][env].get("Z1", {})
        rows.append({"env": env, "method": "offline only (S1)", "budget": 0.0,
                     "regret": float(s1.get("regret_S1", np.nan)),
                     "tokens": float(np.nansum(offtok.to_numpy()) / full), "loads": len(cands)})
        for frac in (0.1, 0.25):
            B = int(round(frac * L.size))
            reg, t, ld = [], [], []
            for _ in range(reps):
                pick, n, loads = _sh_counts(L, B, rng)
                reg.append(test[pick] - best)
                order_tok = np.nanmean(tok, axis=0)          # per-task tokens differ by task; use the model mean
                t.append(float((n * order_tok).sum() / full))
                ld.append(loads)
            rows.append({"env": env, "method": "successive halving", "budget": frac, "regret": float(np.mean(reg)),
                         "tokens": float(np.mean(t)), "loads": float(np.mean(ld))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpt", type=Path, default=None)
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--out", type=Path, default=REPO / "tables/cost_and_prior")
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    tables = analysis_tables(a.runs, "zoo", "e2_eval", "heldout")
    rng = np.random.default_rng(RNG_SEED)

    if a.dpt is not None:
        f2 = fig2a(a.dpt)
        f2.to_csv(a.out / "fig2a.csv", index=False)
        print("FIG2A  Dark Room validation scores (q = 0.5) of each seed's own picks")
        print(f2.round(4).to_string(index=False))
        m = f2.mean(numeric_only=True)
        print(f"  seed means: offline pick U {m.U_off:.4f} L {m.L_off:.4f} D {m.D_off:.4f}; "
              f"online pick U {m.U_on:.4f} L {m.L_on:.4f} D {m.D_on:.4f}")
        print(f"  use advantage {m.U_on - m.U_off:.3f}, collection disadvantage {m.D_off - m.D_on:.3f}, "
              f"validation contrast {m.L_off - m.L_on:.3f}")
        pt = dpt_pool_terminal(a.dpt)
        pt.to_csv(a.out / "dpt_pool_terminal.csv", index=False)
        for fam, g in pt.groupby("family"):
            k = 1 - np.cov(g.offline, g.online, ddof=0)[0, 1] / np.var(g.offline)
            print(f"  {fam}: pool kappa from seed-averaged terminal losses {k:.2f}")

    sens, use, best = prior_sensitivity(a.runs, tables)
    sens.to_csv(a.out / "prior_sensitivity.csv", index=False)
    use.to_csv(a.out / "use_scores_deploy.csv", index=False)
    best.to_csv(a.out / "use_best_deploy.csv", index=False)
    print("\nPRIOR  exact-Bayes swap at the deployment prior (as run) and the training-prior reader (test q = 0.5)")
    print("  CPU Bayes collector + reader reproduces every L_oo; identity L_mm = L_oo + missing + misused holds to "
          f"{sens.identity_max_abs.max():.1e}")
    print(sens.round(3).to_string(index=False))
    e2off = sens[(sens.pool == "e2") & sens.role.str.contains("offline")]
    print("\n  e2 offline picks, mean by env:")
    print(e2off.groupby("env")[["L_mm", "L_oo", "L_oo_train", "missing", "misused", "misread_own_deploy",
                                "misread_own_train", "prior_gap"]].mean().round(3).to_string())
    z = sens[sens.pool == "zoo"]
    print(f"\n  open models (12 cells): misused > missing in {(z.misused > z.missing).sum()} / {len(z)}; "
          f"agent worse than the training-prior reader on its own histories in {(z.misread_own_train > 0).sum()} / {len(z)} "
          f"(mean {z.misread_own_train.mean():.3f} vs deployment-prior {z.misread_own_deploy.mean():.3f})")
    print("\nUSE  best validation use score per environment: training-prior reference (paper) vs deployment-prior")
    print(best.round(3).to_string(index=False))
    print(f"  max use score over all candidates: training ref {use.use_score.max():.3f}, deployment ref {use.use_deploy.max():.3f}")

    data = A.collect(a.runs, expand("e2_eval", "zoo", "heldout"), "final")
    groups = AI.build_groups(data, A.load_protocol())
    costs = llm_costs(a.runs)
    cr = cost_replay(groups, costs, rng, reps=a.reps)
    cr.to_csv(a.out / "cost_replay.csv", index=False)
    cr["fam"] = np.where(cr.label.str.startswith("e2/faultloc"), "e2 faultloc", "other groups")
    print("\nCOST  replay with each candidate's measured cost (relative to full online validation of the same group)")
    print(cr.groupby(["fam", "method", "budget"])[["regret", "gpu", "tokens", "loads", "rounds"]].mean().round(3).to_string())
    per = pd.DataFrame([{"cand": k[0], "env": k[1], **v} for k, v in costs.items()])
    print(f"  per-task online GPU seconds, max/min over candidates within env: "
          + ", ".join(f"{e} {g.sec.max() / g.sec.min():.1f}x" for e, g in per.groupby("env")))

    bx = boxing_cost_replay(a.runs / "boxing" / "zoo", rng)
    bx.to_csv(a.out / "boxing_cost_replay.csv", index=False)
    print("\nBOXING  successive halving with measured per-model tokens (relative to full online validation tokens)")
    print(bx.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
