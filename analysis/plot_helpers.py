"""Shared plot helpers and the peregrines trace."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import GRID, INK, INK2, apply_style, outside_legend, panel_title, sentence_case  # noqa: E402
from e2_sources import EXTENDED  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE
TABLES = HERE / "tables"
BLUE, ORANGE, AQUA, MAG = "#2a78d6", "#eb6834", "#1baf7a", "#b0256f"
RECIPE = {"dpt": ("mixed data", BLUE), "dpt_episodic": ("random-action data", AQUA),
          "dpt_learners": ("learner trajectories", ORANGE)}
OFFLINE = ["offline_loss_E1", "offline_loss_E3", "offline_loss_E10"]
PEREGRINES_EPS = 15.234                       # src/icrl_misrank/boxing/analysis.py, EPS["peregrines"]
LOGGER_NAME = {"search": "search", "random": "random", "qlearner": "Q-learner", "mix": "mixed", "uniform": "uniform",
               "greedy": "greedy", "infogain": "info-gain"}


def picks(ax, off_x, off_y, on_x, on_y):
    ax.scatter(off_x, off_y, s=30, facecolors="none", edgecolors=INK, linewidths=0.8, zorder=4)
    ax.scatter(on_x, on_y, s=40, marker="s", facecolors="none", edgecolors=INK, linewidths=0.75, zorder=4)


def panel_logger(ax, letter="c", offsets=None, xlim=(0.70, 1.02)):
    s = pd.read_csv(TABLES / ("logger_sweep_e2ext" if EXTENDED else "logger_sweep") / "summary.csv")   # six seeds with the A1 switch
    s = s[s.score == "curve"]
    offsets = offsets or {("darkroom", "search"): (-1, 6), ("darkroom", "random"): (-5, 3), ("darkroom", "qlearner"): (-5, -8),
               ("darkroom", "mix"): (-5, -3), ("faultloc", "uniform"): (-5, 3), ("faultloc", "greedy"): (-5, -8),
               ("faultloc", "mix"): (-5, -3), ("faultloc", "infogain"): (-5, 3)}
    for env, colour, marker in (("darkroom", BLUE, "o"), ("faultloc", MAG, "s")):
        q = s[(s.env == env) & s.logger.isin([k[1] for k in offsets if k[0] == env])]
        ax.scatter(q.reliability, q.kendall_tau, s=26, color=colour, marker=marker, edgecolor="white", lw=0.6, zorder=3)
        for r in q.itertuples():
            dx, dy = offsets[(env, r.logger)]
            ax.annotate(LOGGER_NAME[r.logger], (r.reliability, r.kendall_tau), xytext=(dx, dy), textcoords="offset points",
                        ha="left" if dx > 0 else "right", fontsize=6.2, color=INK)
    ax.axhline(0, color=INK2, lw=0.7, ls=":", zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.45, 0.85)
    ax.set_xlabel("split-half reliability")
    ax.set_ylabel(r"Kendall $\tau$ with online loss")
    panel_title(ax, letter, "Reliable, validity varies")
    return [Line2D([], [], marker="o", ls="", ms=4, color=BLUE, label="Dark Room loggers"),
            Line2D([], [], marker="s", ls="", ms=4, color=MAG, label="faultloc loggers")]


def panel_cost(ax, letter="d"):
    a = pd.read_csv(TABLES / "instrument/a4_adaptive.csv")
    a = a[a.label.str.startswith("e2/faultloc")]
    for method, colour, lab in (("uniform online", INK2, "uniform online"), ("successive halving", BLUE, "successive halving")):
        g = a[a.method == method].groupby("budget")[["cost", "regret"]].mean().sort_index()
        ax.plot(g.cost, g.regret, color=colour, lw=1.15, marker="o", ms=2.3, label=lab, zorder=3)
    aops_csv = TABLES / "instrument/a4b_aops.csv"          # analyze_aops.py; cost includes the offline test it needs
    keys = []
    if aops_csv.exists():
        b = pd.read_csv(aops_csv)
        b = b[b.label.str.startswith("e2/faultloc") & (b.method == "A-OPS (offline prior)")]
        g = b.groupby("budget")[["cost", "regret"]].mean().sort_index()
        ax.plot(g.cost, g.regret, color=AQUA, lw=1.15, ls="--", marker="o", ms=2.3, zorder=3)
        keys = [Line2D([], [], color=AQUA, lw=1.15, ls="--", label="A-OPS, offline prior")]
    off = a[a.method == "offline only (S1)"][["cost", "regret"]].mean()
    sh = a[(a.method == "successive halving") & (a.budget == 0.1)][["cost", "regret"]].mean()
    ax.scatter([off.cost], [off.regret], marker="s", s=24, color=ORANGE, edgecolors="white", linewidths=0.4, zorder=5)
    ax.annotate(f"offline test ({off.regret:.2f})", (off.cost, off.regret), xytext=(-3, 5), textcoords="offset points",
                ha="right", fontsize=6.5, color=INK)
    ax.scatter([sh.cost], [sh.regret], s=36, facecolors="none", edgecolors=BLUE, linewidths=0.9, zorder=6)
    ax.annotate(f"10% halving ({sh.regret:.2f})", (sh.cost, sh.regret), xytext=(6, 5), textcoords="offset points",
                fontsize=6.5, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.015, 0.34)
    ax.set_xlabel("cost (share of full online)")
    ax.set_ylabel("test regret")
    panel_title(ax, letter, "Online check, faultloc")
    return [Line2D([], [], color=BLUE, lw=1.15, label="successive halving"), Line2D([], [], color=INK2, lw=1.15, label="uniform online")] + keys


def trace():
    """Confirmatory peregrines task with the median paired difference: Qwen3 32B (offline pick) against Phi-4."""
    def load(cand):
        path = REPO / "runs/boxing/replication" / cand / "peregrines.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        return {r["seed"]: r for r in rows if r["mode"] == "online" and r["status"] == "ok"}

    q32, phi = load("qwen3-32b-fp8"), load("phi4")
    diffs = []
    for seed in sorted(set(q32) & set(phi)):
        a = [e for e in q32[seed]["errors"] if e is not None]
        b = [e for e in phi[seed]["errors"] if e is not None]
        if a and b:
            diffs.append((math.log(np.mean(a) + PEREGRINES_EPS) - math.log(np.mean(b) + PEREGRINES_EPS), seed))
    values = np.array([d for d, _ in diffs])
    med = float(np.median(values))
    seed = min(diffs, key=lambda x: (abs(x[0] - med), x[1]))[1]

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.62), layout="constrained", sharex=True, sharey=True)
    keys = None
    for ax, (name, rec), letter in zip(axes, (("Qwen3 32B", q32[seed]), ("Phi-4", phi[seed])), "ab"):
        times = [float(re.search(r"time: ([0-9.]+?)\.?\s", q).group(1)) for q in rec["questions"]]
        designs = [float(x) for x in rec["designs"]]
        preds = [float(x) if x is not None else np.nan for x in rec["predictions"]]
        ax.scatter(designs, rec["results"], s=11, marker="^", color=INK2, alpha=0.7, lw=0, zorder=2)
        ax.scatter(times, rec["truths"], s=15, marker="x", color=BLUE, lw=0.9, zorder=3)
        ax.scatter(times, preds, s=15, marker="o", color=MAG, lw=0, alpha=0.85, zorder=4)
        for t, p, y in zip(times, preds, rec["truths"]):
            ax.plot([t, t], [p, y], color=GRID, lw=0.7, zorder=1)
        err = float(np.mean([e for e in rec["errors"] if e is not None]))
        panel_title(ax, letter, f"{name}, MSE {err:.0f}")
        ax.set_xlabel("time")
        for i, (d, r) in enumerate(zip(designs, rec["results"])):
            rows.append(dict(seed=seed, model=name, kind="experiment", order=i, time=d, value=r))
        for i, (t, p, y) in enumerate(zip(times, preds, rec["truths"])):
            rows.append(dict(seed=seed, model=name, kind="question", order=i, time=t, value=p, truth=y))
    axes[0].set_ylabel("peregrine count")
    keys = [Line2D([], [], marker="^", color=INK2, ls="", ms=3.5, label="own experiment"),
            Line2D([], [], marker="x", color=BLUE, ls="", ms=4, label="true answer"),
            Line2D([], [], marker="o", color=MAG, ls="", ms=3.5, label="model answer")]
    outside_legend(fig, keys, ncol=3)
    sentence_case(fig).savefig(HERE / "figures" / "fig_trace.pdf")
    plt.close(fig)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "trace_peregrines.csv", index=False)
    print(f"trace task seed {seed}: paired difference {diffs[[s for _, s in diffs].index(seed)][0]:.3f}, "
          f"median {med:.3f}, {len(values)} tasks, share above 0 {float((values > 0).mean()):.2f}")


if __name__ == "__main__":
    apply_style()
    trace()
