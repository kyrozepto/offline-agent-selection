"""Run BoxingGym episodes for one candidate against an OpenAI-compatible endpoint (docs/16, protocol/boxinggym).

Runs in the BoxingGym environment (PyMC, numpy < 2), never in the vLLM one; the two talk over HTTP::

    PYTHONPATH=src BOXING_GYM_ROOT=third_party/boxing-gym python -m icrl_misrank.boxing.run \\
        --base-url http://localhost:8000/v1 --model qwen3-8b --out runs/boxing/pilot/qwen3-8b \\
        --split pilot --tasks 5 --modes online offline zero

Modes: ``online`` (the agent chooses the experiments), ``offline`` (a uniform random logger chooses them and they
are written into the history as the agent's turns) and ``zero`` (no experiments, the prior-only answer). Online
and offline episodes of a task share its parameters, evaluation questions and the episode RNG seed.

Output: ``<out>/<env>.jsonl``, one line per episode, appended as episodes finish; a rerun skips episodes already
recorded as ok, so the command resumes after a disconnect. ``<out>/summary.json`` aggregates format failures,
tokens and errors per environment and mode; ``<out>/DONE`` is written when every episode is ok.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .envs import BINARY, BLIND_SPLITS, ELIGIBLE, SCORE_KIND, SPLIT_BASE, spec
from .harness import Chat, make_task, random_logger, run_episode, task_fingerprint

MODES = ("online", "offline", "shuffled", "zero")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def run_task(job: dict, client=None) -> list[dict]:
    """All requested modes of one task, in a worker process.

    One job per task, so the task template (which for some environments costs tens of seconds of PyMC compilation)
    is built once, and the online and offline episodes see the same parameters and questions. BoxingGym uses the
    global NumPy and ``random`` generators, hence processes, not threads.
    """
    env_name, seed = job["env"], job["seed"]
    recs = []
    try:
        with contextlib.redirect_stdout(io.StringIO()):          # some goals print every evaluation point
            env_cls, goal_cls, params = spec(env_name)
            tmpl = make_task(env_cls, goal_cls, params, seed, job["n_evals"])
            fp = task_fingerprint(tmpl(), job["n_evals"])
        if client is None:
            import openai
            client = openai.OpenAI(base_url=job["base_url"], api_key="EMPTY", timeout=600, max_retries=2)
    except Exception as e:  # noqa: BLE001
        return [dict(**{k: job[k] for k in ("candidate", "env", "split", "index", "seed")}, mode=m, status="error",
                     error="task: " + repr(e)[:500], wall_s=0.0) for m in job["modes"]]
    for mode in job["modes"]:
        rec = {k: job[k] for k in ("candidate", "env", "split", "index", "seed")} | {"mode": mode}
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                goal = tmpl()
                random.seed(seed * 7 + 1)
                np.random.seed(seed * 7 + 1)
                agent = Chat(client, job["model"], temperature=job["temperature"], max_tokens=job["max_tokens"],
                             extra_body=job["extra_body"], merge_system=job.get("merge_system", False))
                ep = run_episode(goal, agent, 0 if mode == "zero" else job["n_experiments"], job["n_evals"],
                                 logger=random_logger if mode in ("offline", "shuffled") else None,
                                 shuffle=mode == "shuffled", ask_prob=env_name in BINARY,
                                 kind=SCORE_KIND.get(env_name, "mse"))
            norm = jsonable([getattr(goal, "norm_mu", None), getattr(goal, "norm_sigma", None)])  # BoxingGym's scale
            rec.update(status="ok", fingerprint=fp, norm=norm,
                       **{k: jsonable(v) for k, v in vars(ep).items() if k != "mode"})
        except Exception as e:  # noqa: BLE001 - recorded and retried on the next run
            # zoo deviation D2: the model's own history overflowing the locked context is final (temperature 0 would
            # overflow again), scored in the analysis as an episode with no parsed answer
            overflow = "maximum context length" in repr(e)
            rec.update(status="context_overflow" if overflow else "error", error=repr(e)[:500])
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        recs.append(rec)
    return recs


def _records(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:                           # a line cut by a disconnect
                continue
    return rows


FINAL = ("ok", "context_overflow")


def done_keys(path: Path) -> set:
    return {(r["seed"], r["mode"]) for r in _records(path) if r.get("status") in FINAL}


def summarize(out: Path, split: str | None = None) -> dict:
    """Per environment and mode: format failures, tokens, retries and errors (the latest record per episode).

    ``split`` restricts the summary to one split (records written before the split field existed count as any)."""
    summary = {}
    for f in sorted(out.glob("*.jsonl")):
        if f.name == "timing.jsonl":                               # serve.py's timing log, not episodes
            continue
        latest = {}
        for r in _records(f):
            if split is not None and r.get("split", split) != split:
                continue
            if r.get("status") == "ok" or (r["seed"], r["mode"]) not in latest:
                latest[(r["seed"], r["mode"])] = r
        by_mode: dict = {}
        for (_, mode), r in latest.items():
            by_mode.setdefault(mode, []).append(r)
        for mode, rs in sorted(by_mode.items()):
            ok = [r for r in rs if r["status"] == "ok"]
            errs = [e for r in ok for e in r["errors"]]
            valid = [e for e in errs if e is not None]
            designs = [s for r in ok for s in r["successes"]] if mode == "online" else []
            mean = (lambda key: round(float(np.mean([r[key] for r in ok])), 2) if ok else None)
            summary[f"{f.stem}/{mode}"] = {
                "episodes": len(rs), "ok": len(ok),
                "answer_parse_rate": round(len(valid) / len(errs), 4) if errs else None,
                "design_valid_rate": round(float(np.mean(designs)), 4) if designs else None,
                "valid_reply_rate": round(1 - sum(r["n_retries"] for r in ok) / max(1, sum(r["n_calls"] for r in ok)), 4)
                if ok else None,
                "calls_per_episode": mean("n_calls"),
                "retries_per_episode": mean("n_retries"),
                "truncated_per_episode": mean("n_truncated"),
                "prompt_tokens_per_episode": mean("prompt_tokens"),
                "completion_tokens_per_episode": mean("completion_tokens"),
                "error_mean": round(float(np.mean(valid)), 4) if valid else None,
                "error_median": round(float(np.median(valid)), 4) if valid else None,
                "wall_s_per_episode": mean("wall_s"),
            }
    return summary


def format_check(out: Path, split: str, threshold: float) -> dict:
    """The zoo format gate (protocol/boxinggym/ZOO_PROTOCOL.md, Section 5): valid replies, valid designs and parsed
    answers, pooled over every online episode of ``split``, each at least ``threshold``."""
    ok = []
    for f in sorted(out.glob("*.jsonl")):
        latest = {}
        for r in _records(f):
            if r.get("split") == split and r["mode"] == "online" and r.get("status") == "ok":
                latest[r["seed"]] = r
        ok += latest.values()
    errs = [e for r in ok for e in r["errors"]]
    designs = [s for r in ok for s in r["successes"]]
    rates = {"valid_reply_rate": 1 - sum(r["n_retries"] for r in ok) / max(1, sum(r["n_calls"] for r in ok)),
             "design_valid_rate": float(np.mean(designs)) if designs else 0.0,
             "answer_parse_rate": sum(e is not None for e in errs) / len(errs) if errs else 0.0}
    return {"split": split, "threshold": threshold, "online_episodes": len(ok),
            **{k: round(v, 4) for k, v in rates.items()}, "pass": bool(ok) and min(rates.values()) >= threshold}


def run_jobs(jobs: list[dict], out: Path, workers: int, label: str) -> None:
    n_eps = sum(len(j["modes"]) for j in jobs)
    print(f"{n_eps} episodes to run in {len(jobs)} tasks ({label})", flush=True)
    t0, n_err, k = time.perf_counter(), 0, 0
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for f in as_completed([pool.submit(run_task, j) for j in jobs]):
            for r in f.result():
                k += 1
                n_err += r["status"] != "ok"
                with open(out / f"{r['env']}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
            print(f"  {k}/{n_eps} episodes done, {n_err} errors, {time.perf_counter() - t0:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--candidate", help="candidate id in the records (default: --model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", nargs="+", default=ELIGIBLE)
    ap.add_argument("--split", "--splits", dest="splits", nargs="+", default=["pilot"], choices=sorted(SPLIT_BASE),
                    help="one or more splits, run in order (all episodes of a split before the next one starts)")
    ap.add_argument("--tasks", type=int, default=5, help="task indices 0..tasks-1 of the split")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--n-experiments", type=int, default=10)
    ap.add_argument("--n-evals", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-think", action="store_true", help="Qwen3: chat_template_kwargs enable_thinking=False")
    ap.add_argument("--merge-system", action="store_true", help="chat templates without a system role (Gemma)")
    ap.add_argument("--format-gate", type=float, default=None, metavar="RATE",
                    help="after the first split, stop (and write DONE) unless the pooled online format rates of that "
                         "split all reach RATE; the result goes to format_gate.json")
    ap.add_argument("--workers", type=int, default=128,
                    help="parallel tasks; each is a mostly idle process (~0.3-0.5 GB), so RAM, not CPU, bounds it")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else None
    wanted = [(sp, e, i, SPLIT_BASE[sp] + i, m) for sp in a.splits for e in a.envs for i in range(a.tasks)
              for m in a.modes]
    label = a.candidate or a.model
    for n_split, split in enumerate(a.splits):
        have = {e: done_keys(out / f"{e}.jsonl") for e in a.envs}
        todo: dict = {}
        for sp, e, i, s, m in wanted:
            if sp == split and (s, m) not in have[e]:
                todo.setdefault((e, i, s), []).append(m)
        jobs = [dict(candidate=label, env=e, split=split, index=i, seed=s, modes=ms,
                     base_url=a.base_url, model=a.model, n_experiments=a.n_experiments, n_evals=a.n_evals,
                     temperature=a.temperature, max_tokens=a.max_tokens, extra_body=extra,
                     merge_system=a.merge_system)
                for (e, i, s), ms in todo.items()]
        run_jobs(jobs, out, a.workers, f"{label}, split {split}")
        if n_split == 0 and a.format_gate is not None and len(a.splits) > 1:
            gate = format_check(out, split, a.format_gate)
            (out / "format_gate.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
            print("format gate:", gate, flush=True)
            if not gate["pass"]:
                remaining = sum((s, m) not in done_keys(out / f"{e}.jsonl") for sp, e, _, s, m in wanted if sp == split)
                if remaining:
                    raise SystemExit(f"{remaining} episodes of split {split} not ok; rerun before the format gate")
                print(f"{label} fails the format gate: later splits are not run", flush=True)
                break
    # zoo protocol Section 3: no error value of a blind split (test splits) is printed or written before
    # eligibility.json is committed; a single unblinded split keeps the legacy summary.json and its printout
    for split in a.splits:
        summ = summarize(out, split)
        if split in BLIND_SPLITS:
            summ = {k: {f: x for f, x in v.items() if not f.startswith("error_")} for k, v in summ.items()}
        (out / f"summary_{split}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        if len(a.splits) == 1 and split not in BLIND_SPLITS:
            (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
            for k, v in summ.items():
                print(k, v)
    print(f"summaries written: {', '.join(f'summary_{sp}.json' for sp in a.splits)} (error fields only for "
          f"{', '.join(sp for sp in a.splits if sp not in BLIND_SPLITS) or 'none'})", flush=True)
    gate_failed = (out / "format_gate.json").exists() and not json.loads(
        (out / "format_gate.json").read_text(encoding="utf-8"))["pass"]
    have = {e: done_keys(out / f"{e}.jsonl") for e in a.envs}
    remaining = sum((s, m) not in have[e] for sp, e, _, s, m in wanted if not (gate_failed and sp != a.splits[0]))
    if remaining:
        raise SystemExit(f"{remaining} episodes not ok; rerun to retry them")
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")


if __name__ == "__main__":
    main()
