"""Exact decision swap for every recorded BoxingGym episode (icrl_misrank.boxing.swap; docs/16).

    BOXING_GYM_ROOT=third_party/boxing-gym PYTHONPATH=src python scripts/boxing_swap.py runs/boxing/pilot [--workers 6]

Runs in the BoxingGym environment (it rebuilds each task from its seed to read the evaluation inputs, and checks the
task fingerprint against the episode). For every candidate directory with episode files it writes
``<cand>/swap/<env>.jsonl``: one line per episode with the swap's answers, its per-question errors (same scale as
the agent's), the posterior-predictive means and medians, and the importance-sampling effective sample size.
Episodes already in the output are skipped. Identical data states (no data in zero-experiment episodes, the same
seeded logger data in every candidate's offline episodes) are computed once.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from icrl_misrank.boxing import envs  # noqa: E402
from icrl_misrank.boxing.harness import make_task, task_fingerprint  # noqa: E402
from icrl_misrank.boxing.swap import errors, eval_queries, swap_answers  # noqa: E402


def load(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def time_shown(rec: dict) -> bool:
    """Death process at the pinned commit hides the query time; the patched harness records its questions."""
    qs = rec.get("questions") or []
    return bool(qs) and any(ch.isdigit() for ch in qs[0])


def _scalar(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def same_task(rec: dict, questions: list, truths: list, rtol: float = 1e-9) -> bool:
    """The rebuilt task equals the episode's: same questions (when recorded), true answers within ``rtol``."""
    if rec.get("questions") is not None and rec["questions"] != questions:
        return False
    t_rec = np.array([_scalar(t) for t in rec["truths"]])
    t_new = np.array(truths)
    return t_rec.shape == t_new.shape and bool(np.all(np.abs(t_rec - t_new) <= rtol * np.maximum(np.abs(t_rec), 1e-12)))


def run_group(env: str, seed: int, recs: list[dict]) -> list[tuple[str, dict]]:
    """All episodes of one task (any candidate, any mode): [(candidate, output line)]."""
    with contextlib.redirect_stdout(io.StringIO()):
        env_cls, goal_cls, params = envs.spec(env, fix_questions="questions" in recs[0])   # pilot: before the fix
        n_evals = len(recs[0]["truths"])
        tmpl = make_task(env_cls, goal_cls, params, seed, n_evals)
        goal = tmpl()
        fp = task_fingerprint(goal, n_evals)
        queries = eval_queries(env, goal)
        goal.eval_pointer = 0
        qa = [goal.get_goal_eval_question(True) for _ in range(n_evals)]
        goal.eval_pointer = 0
        rebuilt_q, rebuilt_t = [q for q, _ in qa], [_scalar(t) for _, t in qa]
    env_obj = goal.env
    if env == "death_process":
        params = {**params, "N": env_obj.N, "lower_bound": env_obj.lower_bound}
    cache, out = {}, []
    for r in recs:
        line = {k: r[k] for k in ("candidate", "env", "seed", "mode")}
        rebuild = "exact"
        if r.get("fingerprint") != fp:
            # the fingerprint hashes str(answer), so a last-bit float difference between the episode's machine
            # (compiled PyTensor on Linux) and this one (Python-mode PyTensor on Windows) changes it; accept the
            # rebuild when the questions match and every true answer agrees to 1e-9 relative (zoo DEVIATIONS D5)
            if not same_task(r, rebuilt_q, rebuilt_t):
                out.append((r["candidate"], {**line, "status": "fingerprint_mismatch"}))
                continue
            rebuild = "float_ulp"
        shown = time_shown(r) if env == "death_process" else True
        key = hashlib.sha1(json.dumps([env, seed, r["data"], shown]).encode()).hexdigest()
        if key not in cache:
            rng = np.random.default_rng(int(key[:15], 16))
            t0 = time.perf_counter()
            res = swap_answers(env, params, r["data"], queries, rng, time_shown=shown)
            res["wall_s"] = round(time.perf_counter() - t0, 2)
            cache[key] = res
        res = cache[key]
        extra = {"swap_brier": [(p - float(t)) ** 2 for p, t in zip(res["pred_mean"], r["truths"])]} \
            if env in envs.BINARY else {}
        out.append((r["candidate"], {**line, "status": "ok", "rebuild": rebuild, "time_shown": shown, "data_key": key[:12],
                                     "swap_errors": errors(env, res["answers"], r["truths"]), **extra, **res}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--cands", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--modes", nargs="*", help="swap only episodes of these modes (default: all)")
    a = ap.parse_args()
    root = Path(a.dir)
    cands = [p for p in sorted(root.iterdir()) if p.is_dir() and (not a.cands or p.name in a.cands)]
    groups: dict = {}
    for c in cands:
        for f in sorted(c.glob("*.jsonl")):
            if f.name == "timing.jsonl" or f.stem not in envs.SPECS:
                continue
            done = {(r["seed"], r["mode"]) for r in load(c / "swap" / f.name) if r.get("status") == "ok"}
            latest = {}
            for r in load(f):
                if r.get("status") == "ok":
                    latest[(r["seed"], r["mode"])] = r
            for (seed, mode), r in latest.items():
                if (seed, mode) not in done and (not a.modes or mode in a.modes):
                    groups.setdefault((f.stem, seed), []).append(r)
    n = sum(len(v) for v in groups.values())
    print(f"{n} episodes in {len(groups)} tasks to swap", flush=True)
    t0, k = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_group, env, seed, recs): (env, seed) for (env, seed), recs in groups.items()}
        for f in as_completed(futs):
            env, seed = futs[f]
            for cand, line in f.result():
                (root / cand / "swap").mkdir(exist_ok=True)
                with open(root / cand / "swap" / f"{env}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(line) + "\n")
                k += 1
            print(f"  {k}/{n} episodes, {time.perf_counter() - t0:.0f} s ({env} {seed})", flush=True)


if __name__ == "__main__":
    main()
