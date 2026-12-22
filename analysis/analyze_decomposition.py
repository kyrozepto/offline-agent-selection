"""Three-collector decomposition of the collection deficit (T1; exploratory, CPU only, no new model calls).

With the logger beta as a third collector next to the agent's own collection policy and an exact Bayes reader b,

    D = L(own, agent) - L(logger, agent)
      = [L(own, b) - L(logger, b)]                                         D_info: own data less informative
      + [(L(own, agent) - L(own, b)) - (L(logger, agent) - L(logger, b))]  D_read: reads own data worse than logger data

which holds exactly task by task. Applied to the offline pick i and the online pick j of a group,

    L_i - L_j = (U_i - U_j) + (D_info,i - D_info,j) + (D_read,i - D_read,j),

so every selection error splits into a use advantage, an information penalty and a reading penalty, all relative to
the logger of the offline test.

Text environments (validation, q = 0.5, the tasks the picks are made on). Everything per task is already on disk
except L(logger, b) at the split prior: the saved ``offline_bayes_L*`` use the training prior, so the logger histories
are regenerated here (they never depend on a candidate) and read by the exact posterior at the split prior. The
regenerated training-prior losses must match the saved ones exactly. The offline selector averages history lengths,
so the logger's history distribution is the uniform mixture over lengths (``curve``); ``full`` uses length T only.

BoxingGym (pooled test tasks, validation-frozen picks). The log-error-ratio metric already splits:
D = e_online - e_offline, D_info = missing (Bayes reader on own vs logger data), D_read = misread_online - e_offline.

    python analysis/analyze_decomposition.py

Writes tables/t1/*.csv and tables/t1_log.txt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from icrl_misrank.llm import rollout as R  # noqa: E402
from icrl_misrank.llm.config import compose_llm, offline_lengths  # noqa: E402
from icrl_misrank.tasks.manifests import load_tasks  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_sources import EXTENDED, e2_candidate_dirs  # noqa: E402

LOGGERS = {"uniform": None,                         # the S1 logger itself (control: must reproduce valid.csv.gz)
           "infogain": "bayes_infogain_q0.5",       # the oracle collector at the validation prior
           "greedy": "bayes_greedy_q0.05_e0.2",     # the trap-prone sft_greedy expert
           "mix": "bayes_infogain_q0.5_e0.5"}       # per-step 50/50 of info-gain and uniform

RUNS = REPO / "runs"
# With the A1 seeds added, write next to the workshop tables: t1/ is an input hashed into protocol/icml/logger_prospective.
OUT = REPO / "tables" / ("t1_e2ext" if EXTENDED else "t1")
LOG = REPO / "tables" / ("t1_e2ext_log.txt" if EXTENDED else "t1_log.txt")
ENVS = ("faultloc", "clinic", "text_bandit")
SWEEP = ("infogain", "greedy", "mix")
TOL = 1e-12
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


# --------------------------------------------------------------------------- text environments

def logger_bayes(env: str) -> tuple[pd.DataFrame, list[int]]:
    """Per validation task and logger: exact Bayes loss after each supplied length, at the split and training priors."""
    cfg = compose_llm(env)
    fam, ecfg = cfg["family"], cfg["llm"]["eval"]
    tasks = load_tasks(fam, ecfg["selection"]["split"], limit=int(ecfg["selection"]["n_tasks"]))
    lengths = sorted(offline_lengths(cfg))
    T = max(lengths)
    q = R.task_q(tasks)
    rows = {"task_id": [r["task_id"] if "task_id" in r else i for i, r in enumerate(tasks.records)]}
    for logger, expert in LOGGERS.items():
        acts = R.logger_actions(tasks, T) if expert is None else R.expert_logger_actions(tasks, expert, T, f"sweep/{logger}")
        runner = R.Runner(tasks)
        st = runner.new_state()
        for L in lengths:
            while st.t < L:
                runner.execute(st, acts[:, st.t], True)
            split = np.empty(len(tasks))
            for qv in np.unique(q):
                m = q == qv
                split[m] = tasks.subset(np.flatnonzero(m)).bayes_loss(float(qv), st.counts[m])
            rows[f"{logger}_bq_L{L}"] = split
            rows[f"{logger}_bt_L{L}"] = tasks.bayes_loss(R.Q_TRAIN, st.counts)
    return pd.DataFrame(rows), lengths


def candidates(env: str) -> list[tuple[str, str, Path]]:
    """(pool group, candidate, final dir) for the fine-tuned pool (one group per seed) and the open-model pool."""
    out = []
    for d in e2_candidate_dirs(RUNS):
        f = d / env / "final" / "valid.csv.gz"
        if f.exists():
            seed = d.name.split("__s")[1].split("-")[0]
            out.append((f"ft_s{seed}", d.name, d / env / "final"))
    for d in sorted((RUNS / "zoo").iterdir()):
        f = d / env / "final" / "valid.csv.gz"
        if f.exists():
            out.append(("open", d.name, d / env / "final"))
    return out


def text_terms(valid: pd.DataFrame, off: pd.DataFrame, bq: pd.DataFrame, logger: str, lengths: list[int],
               variant: str) -> pd.DataFrame:
    """Per-task L, U, B(logger), B(own), D, D_info, D_read for one candidate and logger."""
    Ls = lengths if variant == "curve" else [max(lengths)]
    U = np.mean([off[f"offline_loss_L{L}"].to_numpy() for L in Ls], axis=0)
    Bl = np.mean([bq[f"{logger}_bq_L{L}"].to_numpy() for L in Ls], axis=0)
    Lmm = valid.online_terminal_loss.to_numpy()
    Lmo = valid.online_bayes_loss.to_numpy()
    D = Lmm - U
    d_info = Lmo - Bl
    d_read = (Lmm - Lmo) - (U - Bl)
    return pd.DataFrame({"L": Lmm, "U": U, "B_logger": Bl, "B_own": Lmo, "D": D, "D_info": d_info, "D_read": d_read})


def text_study() -> tuple[pd.DataFrame, pd.DataFrame]:
    cand_rows, sel_rows = [], []
    for env in ENVS:
        bq, lengths = logger_bayes(env)
        checked, worst = 0, 0.0
        for group, cand, d in candidates(env):
            valid = pd.read_csv(d / "valid.csv.gz")
            assert len(valid) == len(bq), (env, cand)
            sources = {"uniform": valid}
            if group.startswith("ft"):
                for lg in SWEEP:
                    f = RUNS / "logger_sweep" / cand / env / "final" / f"{lg}.csv.gz"
                    if f.exists():
                        sources[lg] = pd.read_csv(f)
            for logger, off in sources.items():
                assert (off.task_id.to_numpy() == valid.task_id.to_numpy()).all(), (env, cand, logger)
                for L in lengths:                 # regenerated histories must reproduce the saved Bayes losses
                    err = np.abs(off[f"offline_bayes_L{L}"].to_numpy() - bq[f"{logger}_bt_L{L}"].to_numpy()).max()
                    worst = max(worst, float(err))
                    checked += 1
                for variant in ("curve", "full"):
                    t = text_terms(valid, off, bq, logger, lengths, variant)
                    resid = np.abs(t.D - t.D_info - t.D_read).max()
                    assert resid < TOL, resid
                    cand_rows.append({"env": env, "group": group, "candidate": cand, "logger": logger,
                                      "variant": variant, "n": len(t), **t.mean().to_dict()})
        say(f"[{env}] regenerated logger histories: {checked} (candidate, logger, length) checks, "
            f"max |saved - regenerated| training-prior Bayes loss = {worst:.1e}")
        assert worst == 0.0
    cands = pd.DataFrame(cand_rows)
    for (env, group, logger, variant), g in cands.groupby(["env", "group", "logger", "variant"]):
        g = g.reset_index(drop=True)
        i, j = int(g.U.idxmin()), int(g.L.idxmin())
        a, b = g.loc[i], g.loc[j]
        sel_rows.append({"env": env, "group": group, "logger": logger, "variant": variant, "K": len(g),
                         "offline_pick": a.candidate, "online_pick": b.candidate, "same": i == j,
                         "gap_L": a.L - b.L, "use_adv": a.U - b.U, "info_pen": a.D_info - b.D_info,
                         "read_pen": a.D_read - b.D_read,
                         "D_info_off": a.D_info, "D_read_off": a.D_read, "D_info_on": b.D_info, "D_read_on": b.D_read,
                         "sd_U": g.U.std(ddof=1), "sd_D_info": g.D_info.std(ddof=1), "sd_D_read": g.D_read.std(ddof=1),
                         "cov_U_Dinfo": np.cov(g.U, g.D_info)[0, 1], "cov_U_Dread": np.cov(g.U, g.D_read)[0, 1]})
    return cands, pd.DataFrame(sel_rows)


# --------------------------------------------------------------------------- BoxingGym

def boxing_study() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = RUNS / "boxing" / "zoo" / "analysis"
    res = json.loads((root / "results.json").read_text())
    tt = pd.read_csv(root / "tasks_test.csv")
    tt = tt.dropna(subset=["e_online", "e_offline", "missing", "misread_online"])
    tt = tt.assign(D=tt.e_online - tt.e_offline, D_info=tt.missing, D_read=tt.misread_online - tt.e_offline)
    assert np.abs(tt.D - tt.D_info - tt.D_read).max() < 1e-9
    cands = (tt.groupby(["env", "candidate"])
             .agg(n=("D", "size"), L=("e_online", "mean"), U=("e_offline", "mean"), D=("D", "mean"),
                  D_info=("D_info", "mean"), D_read=("D_read", "mean")).reset_index())
    sel = []
    for env in res["eligible"]:
        z = res["envs"][env]["Z1"]
        i, j = z["pick_S1_offline"], z["pick_online"]
        a = tt[(tt.env == env) & (tt.candidate == i)].set_index("seed")
        b = tt[(tt.env == env) & (tt.candidate == j)].set_index("seed")
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        sel.append({"env": env, "offline_pick": i, "online_pick": j, "same": i == j, "n": len(common),
                    "gap_L": (a.e_online - b.e_online).mean(), "use_adv": (a.e_offline - b.e_offline).mean(),
                    "info_pen": (a.D_info - b.D_info).mean(), "read_pen": (a.D_read - b.D_read).mean(),
                    "paper_excess": z["excess"]})
    return cands, pd.DataFrame(sel)


# --------------------------------------------------------------------------- report

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    say("T1: D = D_info + D_read with the logger as third collector (exploratory; identity checked task by task)")
    cands, sel = text_study()
    cands.to_csv(OUT / "text_candidates.csv", index=False)
    sel.to_csv(OUT / "text_selection.csv", index=False)

    say("\nText environments, uniform logger, curve (the paper's offline selector), validation q = 0.5")
    say("gap = use_adv + info_pen + read_pen (offline pick minus online pick)")
    s = sel[(sel.logger == "uniform") & (sel.variant == "curve")]
    for _, r in s.iterrows():
        say(f"  {r.env:11s} {r.group:6s} K={r.K:2d} off={r.offline_pick:26s} on={r.online_pick:26s} "
            f"gap {r.gap_L:+.3f} = use {r.use_adv:+.3f} + info {r.info_pen:+.3f} + read {r.read_pen:+.3f}")

    say("\nMean over fine-tuned seeds by logger (curve): gap, info penalty, read penalty")
    ft = sel[sel.group.str.startswith("ft") & (sel.variant == "curve")]
    agg = ft.groupby(["env", "logger"])[["gap_L", "use_adv", "info_pen", "read_pen"]].mean()
    for (env, lg), r in agg.iterrows():
        say(f"  {env:11s} {lg:8s} gap {r.gap_L:+.3f} use {r.use_adv:+.3f} info {r.info_pen:+.3f} read {r.read_pen:+.3f}")

    say("\nfaultloc fine-tuned picks, uniform logger, curve: D_info and D_read of each pick (mean over seeds)")
    f = s[s.env == "faultloc"]
    if len(f):
        say(f"  offline pick D_info {f.D_info_off.mean():+.3f} D_read {f.D_read_off.mean():+.3f} | "
            f"online pick D_info {f.D_info_on.mean():+.3f} D_read {f.D_read_on.mean():+.3f}")

    say("\nPool spreads (uniform, curve): sd of U, D_info, D_read across candidates; covariances with U")
    for _, r in s.iterrows():
        say(f"  {r.env:11s} {r.group:6s} sd U {r.sd_U:.3f} D_info {r.sd_D_info:.3f} D_read {r.sd_D_read:.3f} "
            f"cov(U,D_info) {r.cov_U_Dinfo:+.4f} cov(U,D_read) {r.cov_U_Dread:+.4f}")

    bc, bs = boxing_study()
    bc.to_csv(OUT / "boxing_candidates.csv", index=False)
    bs.to_csv(OUT / "boxing_selection.csv", index=False)
    say("\nBoxingGym, pooled test tasks, validation-frozen picks (log-error ratio)")
    for _, r in bs.iterrows():
        say(f"  {r.env:14s} off={r.offline_pick:14s} on={r.online_pick:14s} n={r.n:3d} gap {r.gap_L:+.3f} "
            f"(paper {r.paper_excess:+.3f}) = use {r.use_adv:+.3f} + info {r.info_pen:+.3f} + read {r.read_pen:+.3f}")
    say("BoxingGym candidates, mean over eligible envs: D_info and D_read")
    e = bc[bc.env.isin(bs.env)]
    say(f"  mean |D_info| {e.D_info.abs().mean():.3f}, mean |D_read| {e.D_read.abs().mean():.3f}, "
        f"D_read < 0 (reads own data better) in {(e.D_read < 0).sum()} of {len(e)} cells")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
