"""Train and evaluate the text agents."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import HELDOUT_ENVS, LEAN_ENVS, LLM_DIR, LLM_PROTOCOL, compose_llm, load_recipe


def _root(args) -> Path:
    from ..utils.platform import default_run_root

    return Path(args.run_root) if getattr(args, "run_root", None) else default_run_root()


def _spec(args) -> dict:
    from .zoo import checkpoint_candidate, find_candidate

    if getattr(args, "run_dir", None):
        spec = checkpoint_candidate(args.run_dir, float(args.checkpoint), backend=args.backend or "vllm")
    elif getattr(args, "candidate", None):
        spec = find_candidate(args.zoo, args.candidate)
    elif getattr(args, "model", None):
        spec = {"name": args.name or Path(args.model).name, "model": args.model, "style": args.style,
                "system": "separate", "backend": args.backend or "hf", "pool": list(args.pool or ["adhoc"]),
                "envs": list(LEAN_ENVS), "think_budget": 0}
    else:
        raise SystemExit("give --candidate (zoo), --run-dir + --checkpoint (E2), or --model")
    if getattr(args, "backend", None):
        spec["backend"] = args.backend
    return spec


def _tracker(cfg: dict, job: str, name: str, run_dir: Path):
    from ..utils.tracking import Tracker

    return Tracker(cfg, job_type=job, name=name, run_dir=run_dir, group=cfg.get("experiment"))


def cmd_manifests(args) -> int:
    from ..tasks.manifests import write_manifests

    envs = list(LEAN_ENVS + HELDOUT_ENVS) if args.all else [args.env]
    for env in envs:
        fam = compose_llm(env)["family"]
        splits = args.splits or [s for s in fam["splits"] if s != "train" or args.with_train]
        index = write_manifests(fam, splits, force=args.force)
        for split, e in index["splits"].items():
            print(f"  {env:15s} {split:10s} n={e['n']:5d} q={e['q']} rare={e['n_rare']:5d} final={e['final']} "
                  f"sha256={e['sha256'][:12]}")
    return 0


def cmd_check_backend(args) -> int:
    from ..utils.io import write_json
    from .stack import check_backend, format_report_path

    spec = _spec(args)
    envs = [e for e in (args.envs or spec.get("envs") or LEAN_ENVS)]
    rep = check_backend(spec, envs, n=args.n, compare_vllm=not args.no_vllm)
    write_json(rep, format_report_path(args.run_root, spec["name"]))
    print(json.dumps(rep, indent=2))
    return 0


def _format_excluded(run_root: Path, name: str) -> bool:
    from ..utils.io import read_json
    from .stack import format_report_path

    p = format_report_path(run_root, name)
    return p.exists() and bool(read_json(p).get("excluded_by_format_rule"))


def cmd_eval(args) -> int:
    from ..utils.ledger import GpuLedger
    from .evaluate import PARTS, eval_dir, evaluate_candidate
    from .zoo import build_agent, build_backend

    spec = _spec(args)
    root = _root(args)
    envs = args.envs or [e for e in spec.get("envs", LEAN_ENVS)]
    parts = tuple(args.parts or PARTS[:2])
    if "test" in parts and _format_excluded(root, spec["name"]) and not args.ignore_format_rule:
        raise SystemExit(f"{spec['name']} is excluded by the format rule (llm_checks/{spec['name']}.json); "
                         f"test evaluation refused (protocol/llm/protocol.yaml: exclusions)")
    todo = []
    for env in envs:
        out = eval_dir(root, args.experiment, spec["name"], env, args.phase)
        want = [p for p in parts if args.force or not _part_done(out, p, compose_llm(env), args.phase)]
        if want:
            todo.append((env, want))
    if not todo:
        print(f"[eval] {spec['name']}: everything requested is done")
        return 0
    backend = build_backend(spec, args.backend)
    agent = build_agent(spec, backend, prior_hint=args.prior_hint)
    base = compose_llm(todo[0][0])
    tracker = None if args.no_wandb else _tracker({**base, "experiment": args.experiment}, "llm-eval", spec["name"],
                                                    root / args.experiment / spec["name"])
    with GpuLedger(root, job=f"llm-eval:{args.experiment}", run_name=spec["name"],
                   extra={"model": spec["model"], "envs": [e for e, _ in todo], "parts": list(parts)}):
        for env, want in todo:
            cfg = compose_llm(env, args.overrides)
            out = eval_dir(root, args.experiment, spec["name"], env, args.phase)
            summ = evaluate_candidate(cfg, agent, backend, out, args.phase, tuple(want), run_root=root,
                                      candidate=spec["name"], meta=spec, force=args.force,
                                      allow_protocol_change=args.allow_protocol_change, tracker=tracker)
            print(f"[eval] {spec['name']} / {env}: " + ", ".join(f"{k}={v:.3f}" for k, v in summ.items()))
    if tracker is not None:
        tracker.finish()
    backend.close()
    (root / args.experiment / spec["name"] / f"DONE_{args.phase}_{'-'.join(parts)}").write_text("ok")
    return 0


def cmd_logger_sweep(args) -> int:
    """S1 under other public loggers for one candidate (protocol/llm/LOGGER_SWEEP_PROTOCOL.md)."""
    from ..utils.ledger import GpuLedger
    from .evaluate import eval_dir, evaluate_loggers
    from .zoo import build_agent, build_backend

    spec = _spec(args)
    root = _root(args)
    envs = args.envs or list(spec.get("envs", LEAN_ENVS))
    todo = [e for e in envs if args.force or not all(
        (eval_dir(root, args.experiment, spec["name"], e, "final") / f"{g}.done").exists() for g in args.loggers)]
    if todo:
        backend = build_backend(spec, args.backend)
        agent = build_agent(spec, backend)
        with GpuLedger(root, job=f"llm-logger-sweep:{args.experiment}", run_name=spec["name"],
                       extra={"model": spec["model"], "envs": todo, "loggers": list(args.loggers)}):
            for env in todo:
                out = eval_dir(root, args.experiment, spec["name"], env, "final")
                means = evaluate_loggers(compose_llm(env), agent, backend, out, list(args.loggers), meta=spec, force=args.force)
                print(f"[logger-sweep] {spec['name']} / {env}: " + ", ".join(f"{k}={v:.3f}" for k, v in means.items()))
        backend.close()
    (root / args.experiment / spec["name"] / "DONE").write_text("ok")
    return 0


def _part_done(out: Path, part: str, cfg: dict, phase: str) -> bool:
    if part != "test":
        return (out / f"{part}.done").exists()
    ecfg = cfg["llm"]["eval"]
    splits = [s for s in (ecfg["test_splits"] if phase == "final" else ecfg["pilot_splits"]) if s in cfg["family"]["splits"]]
    return all((out / f"test_{s}.done").exists() for s in splits)


def cmd_sft_data(args) -> int:
    from ..utils.platform import default_data_root
    from .sft_data import build_dataset

    r = load_recipe(args.recipe)
    path = build_dataset(r["recipe"], args.seed, list(r["envs"]), Path(args.data_root or default_data_root()),
                         r["data"].get("n_tasks_per_env"), rebuild=args.rebuild)
    print(f"[sft-data] {path}")
    return 0


def cmd_train(args) -> int:
    from ..utils.config import load_config
    from .config import CONFIG_DIR

    r = load_recipe(args.recipe)
    for o in args.overrides:
        from ..utils.config import parse_override, set_by_path

        k, v = parse_override(o)
        set_by_path(r, k, v)
    base = load_config([CONFIG_DIR / "base.yaml", LLM_DIR / "base.yaml"])
    from .train_common import run_dir_for

    run_dir = run_dir_for(args.experiment, r["recipe"], args.seed, args.run_root)
    tracker = None if args.no_wandb else _tracker({**base, "experiment": args.experiment, "recipe": r}, f"llm-{r['kind']}",
                                                  f"{r['recipe']}__s{args.seed}", run_dir)
    if r["kind"] == "sft":
        from .train_sft import train_sft

        train_sft(r, args.seed, args.experiment, args.run_root, args.data_root, args.max_steps, tracker)
    elif r["kind"] in ("grpo", "rft"):
        from .train_grpo import train_rl

        train_rl(r, args.seed, args.experiment, args.run_root, args.max_steps, tracker)
    else:
        raise SystemExit(f"unknown recipe kind {r['kind']!r}")
    if tracker is not None:
        tracker.finish()
    return 0


def cmd_forks_e2(args) -> int:
    """Forks + decomposition on each e2 seed's offline-selected and online-selected candidate (Lean cut 5)."""
    import pandas as pd

    from .analysis import collect, load_protocol, pick_weights
    from .zoo import checkpoint_candidate

    root = _root(args)
    proto = load_protocol()
    data = collect(root, [args.experiment], args.phase)
    w = pick_weights(data["valid"], proto, "e2", {k: proto["selectors"][k] for k in ("S1_offline_curve", "oracle_online")})
    if w.empty:
        raise SystemExit("no e2 validation results yet")
    picks = w[w.plain_pick][["env", "group", "selector", "candidate"]]
    meta = data["meta"].drop_duplicates("candidate").set_index("candidate")
    todo = sorted(set(picks.candidate))
    print(pd.DataFrame(picks).to_string(index=False))
    rc = 0
    for cand in todo:
        envs = sorted(set(picks[picks.candidate == cand].env))
        m = meta.loc[cand]
        run_dir = root / args.train_experiment / f"{m.recipe}__s{int(m.seed)}"
        spec = checkpoint_candidate(run_dir, float(m.checkpoint), backend=args.backend or "vllm")
        argv = ["eval", "--run-dir", str(run_dir), "--checkpoint", str(float(m.checkpoint)), "--experiment", args.experiment,
                "--phase", args.phase, "--parts", *args.parts, "--envs", *envs, "--no-wandb"]
        if args.run_root:
            argv += ["--run-root", args.run_root]
        if args.backend:
            argv += ["--backend", args.backend]
        print(f"[forks-e2] {spec['name']} on {envs}")
        # one process per candidate: a fresh vLLM engine each time (engines do not reliably release the GPU in-process)
        rc |= subprocess.run([sys.executable, "-m", "icrl_misrank.llm.cli", *argv]).returncode
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m icrl_misrank.llm.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def cand(q, backend_default=None):
        q.add_argument("--zoo", default="lean")
        q.add_argument("--candidate", help="zoo candidate name")
        q.add_argument("--run-dir", help="E2 training run directory")
        q.add_argument("--checkpoint", type=float, default=1.0)
        q.add_argument("--model", help="ad-hoc hub id or path")
        q.add_argument("--name")
        q.add_argument("--style", default="chat", choices=["chat", "base"])
        q.add_argument("--pool", nargs="*")
        q.add_argument("--backend", default=backend_default, choices=["hf", "vllm", "fake"])
        q.add_argument("--run-root")

    q = sub.add_parser("manifests", help="generate / verify text-env manifests")
    q.add_argument("--env", default="clinic")
    q.add_argument("--all", action="store_true")
    q.add_argument("--splits", nargs="*")
    q.add_argument("--with-train", action="store_true")
    q.add_argument("--force", action="store_true")
    q.set_defaults(fn=cmd_manifests)

    q = sub.add_parser("check-backend", help="label tokens, label mass (format rule), vLLM vs HF agreement")
    cand(q)
    q.add_argument("--envs", nargs="*")
    q.add_argument("--n", type=int, default=32)
    q.add_argument("--no-vllm", action="store_true")
    q.set_defaults(fn=cmd_check_backend)

    q = sub.add_parser("eval", help="selectors / online tests / forks / decomposition for one candidate")
    cand(q)
    q.add_argument("--experiment", required=True)
    q.add_argument("--phase", choices=["pilot", "final"], required=True)
    q.add_argument("--envs", nargs="*")
    q.add_argument("--parts", nargs="*", help="subset of: valid test forks decomp decomp_qtrain (default: valid test)")
    q.add_argument("--prior-hint", action="store_true")
    q.add_argument("--force", action="store_true")
    q.add_argument("--allow-protocol-change", action="store_true")
    q.add_argument("--ignore-format-rule", action="store_true")
    q.add_argument("--no-wandb", action="store_true")
    q.add_argument("overrides", nargs="*")
    q.set_defaults(fn=cmd_eval)

    q = sub.add_parser("sft-data", help="build one recipe's SFT dataset")
    q.add_argument("--recipe", required=True)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--data-root")
    q.add_argument("--rebuild", action="store_true")
    q.set_defaults(fn=cmd_sft_data)

    q = sub.add_parser("train", help="train one E2 recipe x seed (sft | grpo | rft)")
    q.add_argument("--recipe", required=True)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--experiment", default="e2")
    q.add_argument("--run-root")
    q.add_argument("--data-root")
    q.add_argument("--max-steps", type=int)
    q.add_argument("--no-wandb", action="store_true")
    q.add_argument("overrides", nargs="*")
    q.set_defaults(fn=cmd_train)

    q = sub.add_parser("forks-e2", help="forks + decomposition on each e2 seed's offline and online picks")
    q.add_argument("--experiment", default="e2_eval")
    q.add_argument("--train-experiment", default="e2")
    q.add_argument("--phase", choices=["pilot", "final"], default="final")
    q.add_argument("--parts", nargs="+", default=["forks", "decomp"])
    q.add_argument("--backend", choices=["hf", "vllm"])
    q.add_argument("--run-root")
    q.set_defaults(fn=cmd_forks_e2)

    q = sub.add_parser("logger-sweep", help="S1 under other public loggers on the validation tasks")
    cand(q)
    q.add_argument("--experiment", default="logger_sweep")
    q.add_argument("--envs", nargs="*")
    q.add_argument("--loggers", nargs="+", default=["infogain", "greedy", "mix"],
                   choices=["uniform", "infogain", "greedy", "mix"])
    q.add_argument("--force", action="store_true")
    q.set_defaults(fn=cmd_logger_sweep)

    return p


def main(argv: list[str] | None = None, exit: bool = True) -> int:
    args = build_parser().parse_args(argv)
    for name in ("parts", "envs", "splits", "experiments", "pools"):
        vals = getattr(args, name, None)
        if isinstance(vals, list) and any("=" in v for v in vals):
            args.overrides = list(getattr(args, "overrides", []) or []) + [v for v in vals if "=" in v]
            setattr(args, name, [v for v in vals if "=" not in v])
    bad = set(getattr(args, "parts", None) or []) - {"valid", "test", "forks", "decomp", "decomp_qtrain"}
    if bad:
        raise SystemExit(f"unknown --parts {sorted(bad)}; choose from valid test forks decomp decomp_qtrain")
    rc = int(args.fn(args) or 0)
    if exit:
        sys.exit(rc)
    return rc


if __name__ == "__main__":
    main()
