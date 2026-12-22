"""Parallel-forms (logger-split) reliability of the offline score (exploratory, post hoc, CPU only). 2026-11-17 review.

Split-half reliability resamples tasks under one logger, so it cannot see a logger's bias. Parallel-forms reliability
asks whether two equally valid forms of the test, built with different loggers, rank candidates alike. Metric and
outputs were fixed in this docstring before any output of this script was read.

Metric. For one group (Dark Room seed or fine-tuned environment and seed), each logger gives a vector of candidate
scores (curve score, mean over validation tasks). Parallel-forms reliability is the mean Spearman correlation over all
logger pairs, and pf_paper is the mean over pairs that include the paper's logger (search or uniform). As in the paper,
clinic and text_bandit use the three new loggers only (their uniform controls failed), so pf_paper is undefined there.
Split-half reliability per group and logger is read from tables/logger_sweep_e2ext/per_group.csv (the paper's values).
Reported: per group pf, pf_paper, the paper logger's split-half reliability and excess; per environment means; and the
Spearman correlation between pf and the paper logger's excess over groups (descriptive).

    python analysis/analyze_parallel_forms.py

Writes tables/parallel_forms/{groups,summary}.csv and tables/parallel_forms_log.txt.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from e2_sources import e2_candidate_dirs  # noqa: E402

RUNS = REPO / "runs"
OUT = REPO / "tables" / "parallel_forms"
LOG = REPO / "tables" / "parallel_forms_log.txt"
PER_GROUP = REPO / "tables" / "logger_sweep_e2ext" / "per_group.csv"
DPT_METHODS = ("dpt", "dpt_episodic", "dpt_learners")
ENVS = ("faultloc", "clinic", "text_bandit")
WITHIN_SWEEP_ONLY = {"clinic", "text_bandit"}
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


def dpt_scores() -> dict[tuple[str, int], pd.DataFrame]:
    """(env, seed) -> candidates x loggers."""
    out = {}
    for seed in range(5):
        cols = {}
        for m in DPT_METHODS:
            st = pd.read_csv(RUNS / "core" / f"darkroom__{m}__s{seed}" / "eval" / "final" / "selection_tasks.csv.gz")
            st = st[st.split == "valid"]
            frames = {"search": st}
            for lg in ("random", "qlearner", "mix"):
                frames[lg] = pd.read_csv(RUNS / "logger_sweep_dpt" / f"darkroom__{m}__s{seed}" / f"{lg}.csv.gz")
            for lg, f in frames.items():
                f = f[f.split == "valid"] if "split" in f.columns else f
                oc = [c for c in f.columns if c.startswith("offline_loss_") and f[c].notna().any()]
                s = f.assign(v=f[oc].mean(1)).groupby("checkpoint").v.mean()
                for ck, v in s.items():
                    cols.setdefault(lg, {})[f"{m}@{ck:g}"] = v
        out[("darkroom", seed)] = pd.DataFrame(cols)
    return out


def llm_scores() -> dict[tuple[str, int], pd.DataFrame]:
    out: dict[tuple[str, int], dict] = {}
    for d in e2_candidate_dirs(RUNS):
        seed = int(d.name.split("__s")[1].split("-")[0])
        for env in ENVS:
            f = d / env / "final" / "valid.csv.gz"
            if not f.exists():
                continue
            row = {"uniform": pd.read_csv(f).offline_curve.mean()}
            for lg in ("infogain", "greedy", "mix"):
                row[lg] = pd.read_csv(RUNS / "logger_sweep" / d.name / env / "final" / f"{lg}.csv.gz").offline_curve.mean()
            out.setdefault((env, seed), {})[d.name] = row
    return {k: pd.DataFrame(v).T for k, v in out.items()}


def main() -> None:
    per = pd.read_csv(PER_GROUP)
    per = per[per.score == "curve"]
    rows = []
    for (env, seed), M in {**dpt_scores(), **llm_scores()}.items():
        paper = "search" if env == "darkroom" else "uniform"
        if env in WITHIN_SWEEP_ONLY:
            M = M.drop(columns=paper)
        assert not M.isna().any().any(), (env, seed)
        pairs = list(itertools.combinations(M.columns, 2))
        rho = {p: spearmanr(M[p[0]], M[p[1]]).statistic for p in pairs}
        pp = [r for p, r in rho.items() if paper in p]
        g = per[(per.env == env) & (per.group == seed)].set_index("logger")
        rows.append({"env": env, "seed": seed, "K": len(M), "loggers": len(M.columns),
                     "pf": float(np.mean(list(rho.values()))), "pf_min": float(min(rho.values())),
                     "pf_paper": float(np.mean(pp)) if pp else np.nan,
                     "split_half_paper": float(g.loc[paper, "reliability"]),
                     "split_half_min": float(g.loc[list(M.columns), "reliability"].min()),
                     "excess_paper": float(g.loc[paper, "excess"]),
                     "excess_max": float(g.loc[list(M.columns), "excess"].max())})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "groups.csv", index=False)
    s = d.groupby("env", sort=False)[["pf", "pf_min", "pf_paper", "split_half_paper", "split_half_min",
                                       "excess_paper", "excess_max"]].mean().reset_index()
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    say("Parallel-forms reliability (mean pairwise Spearman of candidate scores across loggers), curve score\n")
    say(s.round(3).to_string(index=False))
    say("\nPer group")
    say(d.round(3).to_string(index=False))
    say(f"\nAll {len(d)} groups: pf median {d.pf.median():.2f} (range {d.pf.min():.2f} to {d.pf.max():.2f}); "
        f"split-half of every logger at least {d.split_half_min.min():.2f}, median {d.split_half_paper.median():.2f} for the paper logger")
    ok = d.dropna(subset=["pf_paper"])
    r = spearmanr(ok.pf_paper, ok.excess_paper).statistic
    say(f"Groups with the paper logger ({len(ok)}): Spearman(pf_paper, excess_paper) = {r:.2f}; "
        f"Spearman(pf, excess_max) over all = {spearmanr(d.pf, d.excess_max).statistic:.2f}")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
