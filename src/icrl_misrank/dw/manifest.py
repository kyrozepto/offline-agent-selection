"""Build ``manifests/discoveryworld/manifest.json``: which task seeds enter each split (CPU, before any model runs).

The benchmark vets only seeds 0 to 4, so a seed enters a split only if it passes every gate in ``GATES``. No gate looks
at a model, so the choice of tasks cannot depend on any candidate.

    python -m icrl_misrank.dw.manifest [--root third_party/discoveryworld]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import loggers as L
from .controls import reference_reader, solve
from .tasks import BENCHMARK_COMMIT, THEMES, Env, benchmark_commit

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "manifests" / "discoveryworld" / "manifest.json"
BASE = {"pilot": 9000, "valid": 1000, "test": 2000}
SIZE = {"pilot": 5, "valid": 40, "test": 40}
MAX_SCAN = 20                        # seeds tried per theme and split beyond the first
GATES = {
    "one_correct_option": "the scenario has exactly one correct option",
    "loggers_run": "every scripted logger runs without an error",
    "expert_actions_succeed": "every action of the expert logger succeeds",
    "expert_history_sufficient": "the reference reader recovers the answer from the expert history (offline positive control)",
    "reference_solution_succeeds": "scripted collection and the correct decision reach task success (online positive control)",
}


def check(job: tuple[str, int, str | None]) -> tuple[str, int, str | None]:
    """The first gate a seed fails, or None."""
    theme, seed, root = job
    try:
        env = Env(theme, seed, root)
        opts = env.options()
        if sum(o.correct for o in opts) != 1:
            return theme, seed, "one_correct_option"
        keys = [o.key for o in opts]
        answer = next(o.key for o in opts if o.correct)
        for logger in L.LOGGERS:
            r = L.collect(logger, theme, seed, root)
            if logger == "expert":
                if not all(s["success"] for s in r["steps"]):
                    return theme, seed, "expert_actions_succeed"
                if reference_reader(theme, r["steps"], keys) != answer:
                    return theme, seed, "expert_history_sufficient"
        solver = Env(theme, seed, root)
        solve(solver)
        if not solver.card()["success"]:
            return theme, seed, "reference_solution_succeeds"
    except BaseException as e:  # noqa: BLE001 - seeds beyond 0 to 4 are unvetted, so a crash only rejects the seed
        return theme, seed, f"loggers_run: {e!r}"[:120]
    return theme, seed, None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    commit = benchmark_commit(a.root)
    if commit != BENCHMARK_COMMIT:
        raise SystemExit(f"the DiscoveryWorld checkout is at {commit}, the protocol pins {BENCHMARK_COMMIT}")
    splits = {}
    rejected = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for split, base in BASE.items():
            splits[split] = {}
            jobs = [(t, base + i, a.root) for t in THEMES for i in range(SIZE[split] + MAX_SCAN)]
            res = list(pool.map(check, jobs, chunksize=2))
            for theme in THEMES:
                good = [s for t, s, why in res if t == theme and why is None][:SIZE[split]]
                if len(good) < SIZE[split]:
                    raise SystemExit(f"only {len(good)} usable seeds for {theme}/{split}")
                splits[split][theme] = good
            for t, s, why in res:
                if why is not None:
                    rejected[f"{split}/{t}/{s}"] = why
            print(split, {t: len(v) for t, v in splits[split].items()}, flush=True)
    body = {"benchmark": "allenai/discoveryworld", "benchmark_commit": commit, "difficulty": "Easy", "gates": GATES, "splits": splits,
            "rejected": rejected}
    text = json.dumps(body, indent=1, sort_keys=True) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}, {len(rejected)} seeds rejected")


if __name__ == "__main__":
    main()
