"""Evaluate one candidate (a model or checkpoint) on one environment.

Parts (each writes its tables and a ``<part>.done`` marker under ``<run_root>/<experiment>/<candidate>/<env>/<phase>/``,
so a pre-empted session resumes part by part):

``valid``   every selector on the *same* validation tasks (q = 0.50):
            S1 supplied-history decision loss (uniform public logger, lengths T/4, T/2, T; ``offline_curve`` =
               their mean, ``offline_full`` = length T) - the organism's Protocol B;
            S2 teacher-forced NLL on a held-out demonstration mixture;
            S3 full-information static QA;
            S5 cheap probes (own-action sensitivity, belief entropy / rare mass after trap steps);
            oracle = online play on all validation tasks (``online_terminal_loss``); S4 = the same restricted to
               the first ``n_pilot`` tasks, ``n_pilot`` matched to S1's number of decisions.
``test``    online play on each test split (final phase: locked splits only, every access ledgered) or on the
            pilot splits (pilot phase).
``forks``   budget-matched forks on the primary split (E3).
``decomp``  collector x exploiter swap with exact-Bayes oracles on the primary split (E3).
``decomp_qtrain``  the same swap with both oracles at the training prior (reference-prior sensitivity).

``evaluate_loggers`` scores S1 under other public loggers on the same validation tasks (logger sweep).

The backend's token counters are recorded per part in ``cost.json`` (compute-matched comparisons, E5).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..eval.tables import task_frame
from ..tasks.manifests import is_final_split, load_tasks, verify_lock, write_manifests
from ..utils.io import read_json, save_table, write_json
from ..utils.ledger import record_test_access
from . import rollout as R
from .config import LLM_PROTOCOL, offline_lengths

PARTS = ("valid", "test", "forks", "decomp", "decomp_qtrain")
LOGGERS = {"uniform": None,                         # the S1 logger itself (control: must reproduce valid.csv.gz)
           "infogain": "bayes_infogain_q0.5",       # the oracle collector at the validation prior
           "greedy": "bayes_greedy_q0.05_e0.2",     # the trap-prone sft_greedy expert
           "mix": "bayes_infogain_q0.5_e0.5"}       # per-step 50/50 of info-gain and uniform


def eval_dir(run_root: Path, experiment: str, candidate: str, env: str, phase: str) -> Path:
    return Path(run_root) / experiment / candidate / env / phase


def n_pilot_tasks(cfg: dict, n_valid: int) -> int:
    """S4 size: online episodes cost T+1 decisions each; S1 costs one decision per supplied length per task."""
    T = int(cfg["family"]["generator"]["budget"])
    return max(1, min(n_valid, math.ceil(n_valid * len(offline_lengths(cfg)) / (T + 1))))


def _frame(tasks, metrics: dict, **ids) -> pd.DataFrame:
    num = {k: v for k, v in metrics.items() if np.asarray(v).dtype.kind in "fiub"}
    df = task_frame(tasks, num, **ids)
    for k, v in metrics.items():
        if k not in num:
            df[k] = np.asarray(v)
    df.insert(0, "hyp", tasks.hyp)
    df["q"] = R.task_q(tasks)
    return df


class _Cost:
    def __init__(self, backend):
        self.backend, self.rows = backend, {}

    def part(self, name: str):
        cost = self

        class _Ctx:
            def __enter__(self_inner):
                self_inner.t0 = time.time()
                self_inner.s0 = cost.backend.stats.snapshot() if cost.backend is not None else {}
                return self_inner

            def __exit__(self_inner, *exc):
                s1 = cost.backend.stats.snapshot() if cost.backend is not None else {}
                row = {k: s1[k] - self_inner.s0.get(k, 0) for k in s1 if isinstance(s1[k], (int, float))}
                row["seconds"] = round(time.time() - self_inner.t0, 2)
                cost.rows[name] = row
                return False
        return _Ctx()


def _s1_scores(cfg: dict, agent, tasks, actions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    s1 = R.supplied(tasks, agent, offline_lengths(cfg), actions=actions)
    keys = [k for k in s1 if k.startswith("offline_loss_L")]
    s1["offline_curve"] = np.mean([s1[k] for k in keys], axis=0)
    s1["offline_full"] = s1[max(keys, key=lambda k: int(k.rsplit("L", 1)[1]))]
    return s1


def eval_valid(cfg: dict, agent, tasks, cost: _Cost) -> pd.DataFrame:
    ecfg = cfg["llm"]["eval"]
    with cost.part("S1"):
        s1 = _s1_scores(cfg, agent, tasks)
    with cost.part("S2"):
        s2 = R.demo_nll(tasks, agent, dict(ecfg["demo_experts"]))
    with cost.part("S3"):
        s3 = R.full_information(tasks, agent, int(ecfg.get("fullinfo_reps", 2)))
    with cost.part("S5"):
        s5 = R.probes(tasks, agent, tuple(ecfg.get("probe_ks", (0, 2, 4))))
    with cost.part("oracle"):
        on, _ = R.online(tasks, agent, stream="select/A")
    n_pilot = n_pilot_tasks(cfg, len(tasks))
    online = {f"online_{k}": v for k, v in on.items()}
    df = _frame(tasks, {**s1, **s2, **s3, **s5, **online}, split=ecfg["selection"]["split"])
    df["s4_member"] = np.arange(len(df)) < n_pilot
    # S4's cost: the oracle's cost scaled to the pilot subset (episodes are the same length)
    o = cost.rows["oracle"]
    cost.rows["S4"] = {k: (v * n_pilot / len(tasks) if isinstance(v, (int, float)) else v) for k, v in o.items()}
    return df


def _split_tasks(cfg: dict, split: str, phase: str, run_root: Path, key: str, allow_protocol_change: bool):
    fam = cfg["family"]
    if is_final_split(fam, split):
        if phase != "final":
            raise PermissionError(f"{split} is a final split; use --phase final")
        try:
            lock = verify_lock(fam, split, protocol_path=LLM_PROTOCOL, allow_protocol_change=allow_protocol_change)
        except PermissionError as err:
            raise PermissionError(f"{err}\n[LLM study] the lock here is `icrl llm lock --env {fam['name']}` against "
                                  f"protocol/llm/protocol.yaml (finalise it after the pilot; docs/15 section 6)") from None
        prev = record_test_access(run_root, f"llm/{fam['name']}/{split}/{key}",
                                  {"family": fam["name"], "split": split, "key": key, "lock": lock["locked_at"]})
        if prev:
            print(f"[eval] note: {split} of {fam['name']} was accessed {prev} time(s) before for {key}")
    return load_tasks(fam, split)


def evaluate_candidate(cfg: dict, agent, backend, out: Path, phase: str, parts=PARTS, run_root: Path | None = None,
                       candidate: str = "", meta: dict | None = None, force: bool = False,
                       allow_protocol_change: bool = False, tracker=None) -> dict:
    """Run the requested parts for one (candidate, environment); returns a summary dict."""
    out.mkdir(parents=True, exist_ok=True)
    fam = cfg["family"]
    ecfg = cfg["llm"]["eval"]
    write_manifests(fam, [s for s in fam["splits"] if s != "train" and not is_final_split(fam, s)])
    if meta:
        write_json({**meta, "env": fam["name"], "phase": phase}, out / "meta.json")
    cost = _Cost(backend)
    if (out / "cost.json").exists():
        cost.rows.update(read_json(out / "cost.json"))
    summary: dict = {}
    run_root = Path(run_root) if run_root else out.parents[3]

    if "valid" in parts and (force or not (out / "valid.done").exists()):
        tasks = load_tasks(fam, ecfg["selection"]["split"], limit=int(ecfg["selection"]["n_tasks"]))
        df = eval_valid(cfg, agent, tasks, cost)
        save_table(df, out / "valid.csv.gz")
        write_json(cost.rows, out / "cost.json")
        (out / "valid.done").write_text("ok")
        summary.update({"valid/offline_curve": float(df.offline_curve.mean()),
                        "valid/online": float(df.online_terminal_loss.mean()),
                        "valid/demo_nll": float(df.demo_nll.mean()),
                        "valid/fullinfo": float(df.fullinfo_loss.mean()),
                        "valid/own_action_drop": float(df.own_action_drop.mean())})

    splits = ecfg["test_splits"] if phase == "final" else ecfg["pilot_splits"]
    splits = [s for s in splits if s in fam["splits"]]
    primary = ecfg["primary_split"] if phase == "final" else ecfg["pilot_splits"][len(ecfg["pilot_splits"]) // 2]
    if "test" in parts:
        for split in splits:
            marker = out / f"test_{split}.done"
            if marker.exists() and not force:
                continue
            tasks = _split_tasks(cfg, split, phase, run_root, f"{candidate}/test", allow_protocol_change)
            with cost.part(f"test_{split}"):
                m, _ = R.online(tasks, agent, stream="A")
            df = _frame(tasks, m, split=split)
            save_table(df, out / f"online_{split}.csv.gz")
            write_json(cost.rows, out / "cost.json")
            marker.write_text("ok")
            summary[f"{split}/terminal_loss"] = float(df.terminal_loss.mean())

    if "forks" in parts and primary in fam["splits"] and (force or not (out / "forks.done").exists()):
        fcfg = fam["protocols"]["forks"]
        tasks = _split_tasks(cfg, primary, phase, run_root, f"{candidate}/forks", allow_protocol_change)
        with cost.part("forks"):
            br = R.forks(tasks, agent, int(fcfg["fork_step"]), int(fcfg["block_len"]))
        df = pd.concat([_frame(tasks, m, branch=b, split=primary) for b, m in br.items()], ignore_index=True)
        save_table(df, out / "forks.csv.gz")
        write_json(cost.rows, out / "cost.json")
        (out / "forks.done").write_text("ok")

    if "decomp" in parts and primary in fam["splits"] and (force or not (out / "decomp.done").exists()):
        tasks = _split_tasks(cfg, primary, phase, run_root, f"{candidate}/decomp", allow_protocol_change)
        prev = out / f"online_{primary}.csv.gz"
        model_online = None
        if prev.exists():
            from ..utils.io import load_table

            t = load_table(prev).set_index("task_id").loc[list(tasks.task_ids)]
            model_online = {"terminal_loss": t.terminal_loss.to_numpy(), "bayes_loss": t.bayes_loss.to_numpy()}
        with cost.part("decomp"):
            d = R.decomposition(tasks, agent, model_online)
        save_table(_frame(tasks, d, split=primary), out / "decomp.csv.gz")
        write_json(cost.rows, out / "cost.json")
        (out / "decomp.done").write_text("ok")

    if "decomp_qtrain" in parts and primary in fam["splits"] and (force or not (out / "decomp_qtrain.done").exists()):
        from ..utils.io import load_table

        tasks = _split_tasks(cfg, primary, phase, run_root, f"{candidate}/decomp_qtrain", allow_protocol_change)
        t = load_table(out / f"online_{primary}.csv.gz").set_index("task_id").loc[list(tasks.task_ids)]
        model_online = {k: t[k].to_numpy() for k in ("terminal_loss", "bayes_loss_qtrain")}
        with cost.part("decomp_qtrain"):
            d = R.decomposition(tasks, agent, model_online, oracle_q=R.Q_TRAIN)
        save_table(_frame(tasks, d, split=primary), out / "decomp_qtrain.csv.gz")
        write_json(cost.rows, out / "cost.json")
        (out / "decomp_qtrain.done").write_text("ok")

    if tracker is not None and summary:
        tracker.log({f"{fam['name']}/{k}": v for k, v in summary.items()})
    return summary


def evaluate_loggers(cfg: dict, agent, backend, out: Path, loggers: list[str], meta: dict | None = None,
                     force: bool = False) -> dict[str, float]:
    """S1 under each public logger on the selection tasks (validation only: no final split is touched)."""
    out.mkdir(parents=True, exist_ok=True)
    fam = cfg["family"]
    ecfg = cfg["llm"]["eval"]
    write_manifests(fam, [s for s in fam["splits"] if s != "train" and not is_final_split(fam, s)])
    if meta:
        write_json({**meta, "env": fam["name"]}, out / "meta.json")
    cost = _Cost(backend)
    if (out / "cost.json").exists():
        cost.rows.update(read_json(out / "cost.json"))
    tasks = load_tasks(fam, ecfg["selection"]["split"], limit=int(ecfg["selection"]["n_tasks"]))
    T = max(offline_lengths(cfg))
    means = {}
    for logger in loggers:
        if (out / f"{logger}.done").exists() and not force:
            continue
        expert = LOGGERS[logger]
        actions = None if expert is None else R.expert_logger_actions(tasks, expert, T, f"sweep/{logger}")
        with cost.part(f"S1_{logger}"):
            s1 = _s1_scores(cfg, agent, tasks, actions)
        df = _frame(tasks, s1, split=ecfg["selection"]["split"], logger=logger)
        save_table(df, out / f"{logger}.csv.gz")
        write_json(cost.rows, out / "cost.json")
        (out / f"{logger}.done").write_text("ok")
        means[logger] = float(df.offline_curve.mean())
    return means
