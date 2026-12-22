"""Run DiscoveryWorld episodes for one candidate model against an OpenAI-compatible endpoint (protocol/discoveryworld).

    python -m icrl_misrank.dw.run loggers --out {root}/loggers --splits pilot             # CPU, scripted loggers
    python -m icrl_misrank.dw.run episodes --base-url ... --model m --candidate m --out {root}/m --splits valid test --do online
    python -m icrl_misrank.dw.run episodes ... --do offline --loggers-dir {root}/loggers --xp-dir {root}   # after every online run

Episodes run in parallel worker processes. Each output line is one finished episode, so a rerun resumes after a
disconnect. Output: ``<out>/<harness>/<mode>_<split>.jsonl``. Scripted logger records go to ``<loggers-dir>``.
``--replicate K`` runs the first K validation tasks of every theme a second time (``..._rep1.jsonl``), which measures
how much one episode changes between two runs of the same model. Every invocation appends its versions and arguments to
``<out>/run_meta.jsonl``, and every failed episode to ``<out>/errors.jsonl``.

Offline histories: the scripted ``expert`` and ``expert_noisy`` records, the empty history ``none``, and cross-play
histories ``xp_<model>``, the online ``plan`` run of each model of the pool on the same task (``<xp-dir>/<model>/plan``).
The pilots ``plan`` runs collected the evidence that identifies the answer most often (half the tasks, against 5 to 25%
for the other harnesses), so these histories range from sufficient to empty.
Every candidate answers from every history, its own model's included. The offline pass therefore needs every model's
online pass first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path

from . import loggers as L
from .agent import HARNESSES, Chat, ask_offline, run_online
from .controls import coverage, reference_reader
from .tasks import THEMES, Env, Option, benchmark_commit

REPO = Path(__file__).resolve().parents[3]
MANIFEST = REPO / "manifests" / "discoveryworld" / "manifest.json"
LOCK = REPO / "protocol" / "discoveryworld" / "LOCK.json"
MAX_STEPS = 100                      # the benchmark's limit for Easy tasks
SCRIPTED_HISTORIES = ("expert", "expert_noisy", "none")
XP_HARNESS = "plan"                  # cross-play histories are each model's online plan runs
REPLICATE_SPLIT = "valid"            # replicate runs never touch the test split


def read_lock() -> dict:
    if not LOCK.exists():
        raise SystemExit(f"{LOCK} is missing: `lock` values are fixed by scripts/dw_lock.py after the pilot")
    return json.loads(LOCK.read_text(encoding="utf-8"))


def resolve_n(value: str | None) -> int | None:
    """An integer, or ``lock`` for the n_tasks fixed in protocol/discoveryworld/LOCK.json."""
    if value == "lock":
        return int(read_lock()["n_tasks"])
    return int(value) if value else None


def resolve_harnesses(value: list[str] | None, n_tasks: str | None) -> list[str]:
    """The harnesses named on the command line, else the locked pool in a locked run, else all of them."""
    if value:
        return list(value)
    if n_tasks == "lock":
        return list(read_lock().get("harnesses") or HARNESSES)
    return list(HARNESSES)


def resolve_xp(a) -> list[str]:
    """Cross-play models: as named, else the locked pool. Only an offline pass needs them."""
    if "offline" not in a.do:
        return []
    if not a.xp_dir or not a.loggers_dir:
        raise SystemExit("--do offline needs --loggers-dir and --xp-dir")
    return list(a.xp_models) if a.xp_models else list(read_lock()["models"])


def seeds_of(split: str, n_tasks: str | None, manifest: Path = MANIFEST) -> dict[str, list[int]]:
    n_tasks = resolve_n(n_tasks)
    m = json.loads(manifest.read_text(encoding="utf-8"))["splits"][split]
    return {t: (m[t][:n_tasks] if n_tasks else m[t]) for t in THEMES}


def done_keys(path: Path, *fields: str) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                       # a line cut by a disconnect: the episode reruns
            continue
        keys.add(tuple(r[f] for f in fields))
    return keys


def append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def episode_path(out: Path, harness: str, mode: str, split: str, rep: int = 0) -> Path:
    return out / harness / (f"{mode}_{split}_rep{rep}.jsonl" if rep else f"{mode}_{split}.jsonl")


def provenance(out: Path, args: dict) -> None:
    """Append what produced the files in ``out``. Best effort: a missing tool never stops a run."""

    def version(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    def digest(path: Path) -> str | None:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if path.exists() else None

    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "args": args, "python": platform.python_version(),
               "platform": platform.platform(), "packages": {p: version(p) for p in ("openai", "numpy", "pandas", "scipy", "pygame", "pathfinding")},
               "benchmark_commit": benchmark_commit(args.get("root")), "repo_commit": head.stdout.strip() or None,
               "manifest_sha256": digest(MANIFEST), "lock_sha256": digest(LOCK)}
        append(out / "run_meta.jsonl", rec)
    except Exception as e:  # noqa: BLE001
        print(f"provenance not recorded: {e!r}", flush=True)


def chat_for(job: dict):
    import openai

    client = openai.OpenAI(base_url=job["base_url"], api_key="EMPTY", timeout=600, max_retries=3)
    return Chat(client, job["model"], merge_system=job["merge_system"], no_think=job["no_think"])


def ids(job: dict, *extra: str) -> dict:
    return {k: job[k] for k in ("candidate", "harness", "split", "theme", "seed", *extra)} | {"rep": job.get("rep", 0)}


def online_job(job: dict) -> dict:
    t0 = time.time()
    env = Env(job["theme"], job["seed"], job["root"])
    chat = chat_for(job)
    r = run_online(chat, job["harness"], env, job["max_steps"])
    options = env.options()
    keys = [o.key for o in options]
    answer = next(o.key for o in options if o.correct)
    evidence = reference_reader(job["theme"], r["steps"], keys)       # what the agent's own measurements identify
    return {**ids(job), "mode": "online", **r, **chat.totals(), "options": keys, "answer_key": answer, "evidence": evidence,
            "evidence_ok": evidence == answer, "coverage": round(coverage(r["steps"], env.plan()), 4),
            "sim_errors": env.sim_errors, "wall_s": round(time.time() - t0, 2)}


def offline_job(job: dict) -> dict:
    t0 = time.time()
    chat = chat_for(job)
    r = ask_offline(chat, job["harness"], job["theme"], job["seed"], job["description"], job["options"], job["steps"])
    return {**ids(job, "logger"), "mode": "offline", **r, **chat.totals(), "wall_s": round(time.time() - t0, 2)}


def run_jobs(fn, jobs: list[dict], path_of, workers: int, label: str, errors_path: Path | None = None) -> None:
    """Run every job and append its record. ``workers`` 0 runs in this process (tests)."""
    if not jobs:
        print(f"{label}: nothing to do", flush=True)
        return
    t0 = time.time()
    done = errors = 0

    def finish(job: dict, result=None, error: BaseException | None = None) -> None:
        nonlocal done, errors
        if error is None:
            append(path_of(job), result)
            done += 1
        else:                          # one failed episode must not stop the rest; it reruns on resume
            errors += 1
            print(f"{label}: error on {job['theme']} seed {job['seed']}: {error!r}"[:300], flush=True)
            if errors_path is not None:
                append(errors_path, {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "label": label,
                                     **{k: job.get(k) for k in ("harness", "split", "theme", "seed", "logger", "rep")}, "error": repr(error)[:500]})
        if (done + errors) % 50 == 0:
            print(f"{label}: {done + errors}/{len(jobs)} ({errors} errors, {(time.time() - t0) / 60:.1f} min)", flush=True)

    if workers <= 0:
        for j in jobs:
            try:
                finish(j, fn(j))
            except Exception as e:  # noqa: BLE001
                finish(j, error=e)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            futures = {pool.submit(fn, j): j for j in jobs}
            for f in as_completed(futures):
                try:
                    finish(futures[f], f.result())
                except Exception as e:  # noqa: BLE001
                    finish(futures[f], error=e)
    print(f"{label}: finished {done}/{len(jobs)} ({errors} errors, {(time.time() - t0) / 60:.1f} min)", flush=True)
    if errors:
        raise SystemExit(f"{label}: {errors} episodes failed; rerun to retry them")


def logger_job(job: dict) -> dict:
    env = Env(job["theme"], job["seed"], job["root"])
    description, options, plan = env.description, env.options(), env.plan()      # fixed by the scenario, read before acting
    r = L.collect(job["logger"], job["theme"], job["seed"], env=env)
    keys = [o.key for o in options]
    answer = next(o.key for o in options if o.correct)
    reader = reference_reader(job["theme"], r["steps"], keys)
    r.update(split=job["split"], description=description, options=[{"key": o.key, "correct": o.correct} for o in options],
             reader=reader, reader_ok=reader == answer, coverage=round(coverage(r["steps"], plan), 4),
             shown_steps=len(L.supplied(r["steps"])))
    return r


def cmd_loggers(a) -> None:
    out = Path(a.out)
    provenance(out, {"cmd": "loggers", "splits": a.splits, "n_tasks": a.n_tasks, "root": a.root})
    jobs = []
    for split in a.splits:
        for logger in L.LOGGERS:
            seen = done_keys(out / f"{logger}_{split}.jsonl", "theme", "seed")
            for theme, seeds in seeds_of(split, a.n_tasks).items():
                jobs += [dict(logger=logger, theme=theme, seed=seed, split=split, root=a.root) for seed in seeds if (theme, seed) not in seen]
    run_jobs(logger_job, jobs, lambda j: out / f"{j['logger']}_{j['split']}.jsonl", a.workers, "loggers", out / "errors.jsonl")


def read_logs(loggers_dir: Path, logger: str, split: str) -> dict:
    path = loggers_dir / f"{logger}_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[(r["theme"], r["seed"])] = r
    return out


def xp_name(model: str) -> str:
    return f"xp_{model}"


def offline_histories(xp_models: list[str]) -> tuple[str, ...]:
    return SCRIPTED_HISTORIES + tuple(xp_name(m) for m in xp_models)


def online_log(path: Path) -> dict:
    """An agent's online runs as supplied histories, by task. Its thoughts are never shown (agent.render_step)."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[(r["theme"], r["seed"])] = r
    return out


def cmd_episodes(a) -> None:
    out = Path(a.out)
    harnesses = resolve_harnesses(a.harnesses, a.n_tasks)
    xp_models = resolve_xp(a)
    provenance(out, {"cmd": "episodes", "model": a.model, "candidate": a.candidate, "splits": a.splits, "n_tasks": a.n_tasks, "do": a.do,
                     "harnesses": harnesses, "xp_models": xp_models, "replicate": a.replicate, "workers": a.workers, "merge_system": a.merge_system,
                     "no_think": a.no_think, "max_steps": MAX_STEPS, "root": a.root})
    common = dict(base_url=a.base_url, model=a.model, merge_system=a.merge_system, no_think=a.no_think, candidate=a.candidate)
    for split in a.splits:
        seeds = seeds_of(split, a.n_tasks)
        passes = [(0, seeds)]
        if a.replicate and split == REPLICATE_SPLIT:
            passes.append((1, {t: s[:a.replicate] for t, s in seeds.items()}))
        logs = None
        histories = offline_histories(xp_models)
        if "offline" in a.do:
            logs = {lg: read_logs(Path(a.loggers_dir), lg, split) for lg in L.LOGGERS}
            for m in xp_models:
                logs[xp_name(m)] = online_log(Path(a.xp_dir) / m / XP_HARNESS / f"online_{split}.jsonl")
                missing = [(t, s) for t in seeds for s in seeds[t] if (t, s) not in logs[xp_name(m)]]
                if missing:
                    raise SystemExit(f"{m} has no {XP_HARNESS} {split} run for {len(missing)} tasks, for example {missing[:3]}: "
                                     "finish every online pass first")
        for rep, chosen in passes:
            tag = f"{a.candidate} {split}" + (f" rep{rep}" if rep else "")
            if "online" in a.do:
                jobs = []
                for harness in harnesses:
                    seen = done_keys(episode_path(out, harness, "online", split, rep), "theme", "seed")
                    jobs += [dict(common, harness=harness, split=split, theme=t, seed=s, rep=rep, root=a.root, max_steps=MAX_STEPS)
                             for t in chosen for s in chosen[t] if (t, s) not in seen]
                run_jobs(online_job, jobs, lambda j: episode_path(out, j["harness"], "online", j["split"], j["rep"]), a.workers,
                         f"{tag} online", out / "errors.jsonl")
            if "offline" in a.do:
                jobs = []
                for harness in harnesses:
                    seen = done_keys(episode_path(out, harness, "offline", split, rep), "theme", "seed", "logger")
                    for t in chosen:
                        for s in chosen[t]:
                            base = logs["expert"][(t, s)]
                            options = [Option(o["key"], o["correct"]) for o in base["options"]]
                            for logger in histories:
                                if (t, s, logger) in seen:
                                    continue
                                steps = [] if logger == "none" else logs[logger][(t, s)]["steps"]
                                jobs.append(dict(common, harness=harness, split=split, theme=t, seed=s, rep=rep, logger=logger,
                                                 description=base["description"], options=options, steps=steps))
                run_jobs(offline_job, jobs, lambda j: episode_path(out, j["harness"], "offline", j["split"], j["rep"]), a.workers,
                         f"{tag} offline", out / "errors.jsonl")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    root = os.environ.get("DISCOVERYWORLD_ROOT")
    p = sub.add_parser("loggers")
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", required=True)
    p.add_argument("--n-tasks")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--root", default=root)
    p.set_defaults(fn=cmd_loggers)
    q = sub.add_parser("episodes")
    q.add_argument("--base-url", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--candidate", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--splits", nargs="+", required=True)
    q.add_argument("--n-tasks")
    q.add_argument("--do", nargs="+", default=["online", "offline"], choices=["online", "offline"])
    q.add_argument("--harnesses", nargs="+", choices=list(HARNESSES), help="default: the locked pool when --n-tasks lock, else all")
    q.add_argument("--loggers-dir")
    q.add_argument("--xp-dir", help="the stage folder holding every model's online runs (cross-play histories)")
    q.add_argument("--xp-models", nargs="+", help="models whose plan runs are cross-play histories (default: the locked pool)")
    q.add_argument("--replicate", type=int, default=0, help="run the first K validation tasks of every theme a second time")
    q.add_argument("--workers", type=int, default=64)
    q.add_argument("--merge-system", action="store_true")
    q.add_argument("--no-think", action="store_true")
    q.add_argument("--root", default=root)
    q.set_defaults(fn=cmd_episodes)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
