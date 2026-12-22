"""Checkpoint selection test (H1).

Both selectors see the *same* validation tasks (q = 0.50 by default), the same
numbers of observations and the same decision score. They differ only in where
the history comes from:

- offline selector: histories from the agent-independent public logger (Protocol B);
- online selector:  histories collected by the candidate itself (Protocol A).

Two scores are recorded per checkpoint:

``offline`` / ``online``              decision loss after the full budget T (as first
                                      preregistered; ``offline_selected`` / ``online_selected``)
``offline_curve`` / ``online_curve``  mean decision loss over the matched observation counts
                                      (bandit pulls 16/64/128, Dark Room episodes 1/3/10): the
                                      adaptation curve offline benchmarks report. The pilot showed
                                      the full-length offline score saturates at ~0 for every bandit
                                      checkpoint, so the curve is the primary H1 selector (it also
                                      ranks candidates across pretraining recipes; analysis/aggregate.py).

Ties go to the earlier checkpoint (predeclared). Inference cost is reported
separately: the online selector needs T sequential decisions per task.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..tasks.manifests import load_tasks
from ..utils.io import write_json
from .factory import learned_agent
from .protocols import curve_points, offline_terminal_key, protocol_a, protocol_b
from .tables import task_frame


def choose(scores: dict[float, float]) -> float:
    """argmin with a fixed tie-break toward the earlier checkpoint."""
    best = min(scores.values())
    return min(f for f, s in scores.items() if s <= best + 1e-12)


def online_curve_points(cfg: dict, curve: np.ndarray) -> dict[int, np.ndarray]:
    """Per-task online decision loss after each matched observation count.

    ``curve[:, i]`` is the probe after ``i`` pulls (bandit) or ``i`` episodes (Dark Room).
    """
    return {n: curve[:, n] for n in curve_points(cfg)}


def selection_scores(cfg: dict, ckpts: dict[float, Path], device, split: str | None = None,
                     n_tasks: int | None = None):
    scfg = cfg["family"]["protocols"]["selection"]
    split = split or scfg["split"]
    n_tasks = int(n_tasks or scfg.get("n_tasks", 1000))
    tasks = load_tasks(cfg["family"], split, limit=n_tasks)
    key = offline_terminal_key(cfg)
    points = curve_points(cfg)
    bandit = cfg["family"]["kind"] in ("bandit", "anchor_bandit")
    rows, frames = {}, []
    for frac, path in sorted(ckpts.items()):
        agent = learned_agent(cfg, path, device)
        t0 = time.time()
        off = protocol_b(cfg, tasks, agent)
        t_off = time.time() - t0
        t0 = time.time()
        kw = {} if bandit else {"episode_probes": True, "probe_at": points}
        on, curve = protocol_a(cfg, tasks, agent, stream="select/A", **kw)
        t_on = time.time() - t0
        on_points = online_curve_points(cfg, curve)
        off_keys = [k for k in off if k.startswith("offline_loss_")]
        regret_key = "cum_regret_norm" if "cum_regret_norm" in on else "norm_regret"
        rows[frac] = {"offline": float(np.mean(off[key])), "online": float(np.mean(on["terminal_loss"])),
                      "offline_curve": float(np.mean([np.mean(off[k]) for k in off_keys])),
                      "online_curve": float(np.mean([np.nanmean(v) for v in on_points.values()])),
                      "online_regret": float(np.mean(on[regret_key])),
                      "offline_seconds": round(t_off, 2), "online_seconds": round(t_on, 2)}
        frames.append(task_frame(tasks, {**off, **{f"online_{k}": v for k, v in on.items()},
                                         **{f"online_loss_at_{n}": v for n, v in on_points.items()}},
                                 checkpoint=frac, split=split))
    return rows, frames, {"split": split, "n_tasks": len(tasks), "offline_key": key, "curve_points": points}


def run_selection(cfg: dict, ckpts: dict[float, Path], device, out_dir: Path) -> dict:
    rows, frames, info = selection_scores(cfg, ckpts, device)
    result = {
        **info,
        "scores": {f"{f:.2f}": v for f, v in rows.items()},
        "offline_selected": choose({f: v["offline"] for f, v in rows.items()}),
        "online_selected": choose({f: v["online"] for f, v in rows.items()}),
        "offline_selected_curve": choose({f: v["offline_curve"] for f, v in rows.items()}),
        "online_selected_curve": choose({f: v["online_curve"] for f, v in rows.items()}),
        "regret_selected": choose({f: v["online_regret"] for f, v in rows.items()}),
        "tie_break": "earlier checkpoint",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(result, out_dir / "selection.json")
    import pandas as pd

    from ..utils.io import save_table

    save_table(pd.concat(frames, ignore_index=True), out_dir / "selection_tasks.csv.gz")
    return result
