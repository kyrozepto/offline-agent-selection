"""Run one paper experiment or all of them. See gpu/README.md for the environments."""
import argparse
import itertools
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("dpt", "open-models", "finetune", "boxinggym", "discoveryworld")
OPEN = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "gemma3-1b",
        "gemma3-4b", "gemma3-12b", "llama3.2-3b", "llama3.1-8b", "phi4-mini", "phi4",
        "olmo3-7b-sft", "olmo3-7b-dpo", "olmo3-7b-instruct")
STAGES_OLMO = ("olmo2-7b-base", "olmo2-7b-sft", "olmo2-7b-dpo", "olmo2-7b-instruct")
RECIPES = ("sft_infogain", "sft_greedy", "sft_answer_only", "grpo_outcome")
BOXING = ("qwen3-8b", "llama3.1-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma3-12b", "phi4",
          "olmo3-7b-instruct", "qwen3-4b", "gemma3-4b", "llama3.2-3b", "olmo3-7b-sft", "olmo3-7b-dpo")
DW = ("phi4", "gemma3-12b", "qwen3-14b", "qwen3-32b-fp8")
PY = sys.executable
LLM = [PY, "-m", "icrl_misrank.llm.cli"]


def text_jobs(stage, root):
    yield [*LLM, "manifests", "--all", "--with-train"]
    evaluate = [*LLM, "eval", "--phase", "final", "--no-wandb"]
    if stage == "open-models":
        for model in (*OPEN, "olmo3-7b-base", *STAGES_OLMO):
            yield [*LLM, "check-backend", "--candidate", model]
        for model in OPEN:
            yield [*evaluate, "--candidate", model, "--experiment", "zoo", "--parts", "valid", "test"]
        for model in ("qwen3-1.7b", "qwen3-8b", "llama3.1-8b", "olmo3-7b-instruct"):
            yield [*evaluate, "--candidate", model, "--experiment", "zoo", "--parts", "forks", "decomp"]
        for model in (*STAGES_OLMO, *OPEN):
            extra = ["--envs", "clinic_heldout"] if model in OPEN else []
            yield [*evaluate, "--candidate", model, "--experiment", "heldout", *extra, "--parts", "valid", "test"]
        return

    for experiment, seeds in (("e2_eval", range(3)), ("e2_ext_eval", range(3, 6))):
        for recipe, seed in itertools.product(RECIPES, seeds):
            args = ["--recipe", recipe, "--seed", str(seed)]
            if recipe.startswith("sft"):
                yield [*LLM, "sft-data", *args]
            yield [*LLM, "train", *args, "--experiment", "e2", "--no-wandb"]
            for fraction in ("0.25", "0.50", "1.00"):
                checkpoint = ["--run-dir", root / "e2" / f"{recipe}__s{seed}", "--checkpoint", fraction]
                yield [*evaluate, *checkpoint, "--experiment", experiment, "--parts", "valid", "test"]
                yield [*LLM, "logger-sweep", *checkpoint]
        parts = ["forks"] if experiment == "e2_eval" else []
        yield [*LLM, "forks-e2", "--experiment", experiment, "--parts", *parts, "decomp", "decomp_qtrain"]


def boxing_jobs(root):
    bg = os.environ.get("BOXING_PYTHON", ".gpu-boxing/bin/python")
    zoo = root / "boxing/zoo"
    serve = [PY, "-m", "icrl_misrank.boxing.serve", "--keep-weights", "--bg-python", bg]
    envs = ["death_process", "dugongs", "peregrines", "irt", "hyperbolic_temporal_discount", "location_finding"]
    for second in (False, True):
        for model in BOXING:
            if second and model in ("gemma3-4b", "olmo3-7b-instruct"):
                continue
            splits = ["test2"] if second else ["valid", "test"]
            gate = [] if second else ["--format-gate", "0.9"]
            yield [*serve, "--candidate", model, "--out", zoo / model,
                   "--done-marker", "DONE_test2" if second else "DONE", "--", "--splits", *splits,
                   "--tasks", "30", "--modes", "online", "offline", "shuffled", "zero", *gate, "--envs", *envs]
    yield [bg, "scripts/boxing_swap.py", zoo]
    yield [PY, "-m", "icrl_misrank.boxing.analysis", "eligibility", zoo]
    # The confirmatory run froze these two candidates and stopped at its first look.
    rep = root / "boxing/replication"
    for model in ("qwen3-32b-fp8", "phi4"):
        modes = ["online", "zero"] if model == "qwen3-32b-fp8" else ["online"]
        yield [*serve, "--candidate", model, "--out", rep / model, "--", "--splits", "replication",
               "--tasks", "300", "--envs", "peregrines", "--modes", *modes]
    yield [bg, "scripts/boxing_swap.py", rep, "--modes", "zero"]


def discovery_jobs(root):
    dw = os.environ.get("DW_PYTHON", ".gpu-discovery/bin/python")
    out = root / "dw/main"
    tasks = ["--splits", "valid", "test", "--n-tasks", "lock"]
    yield [dw, "-m", "icrl_misrank.dw.run", "loggers", "--out", out / "loggers", *tasks]
    for mode in ("online", "offline"):
        for model in DW:
            extra = ["--loggers-dir", out / "loggers", "--xp-dir", out] if mode == "offline" else []
            yield [PY, "-m", "icrl_misrank.dw.serve", "--candidate", model, "--out", out / model,
                   "--dw-python", dw, "--keep-weights", "--done-marker", f"DONE_{mode}", "--",
                   *tasks, "--replicate", "3", "--do", mode, *extra]
    yield [PY, "-m", "icrl_misrank.dw.analysis", "freeze", out]


def jobs(stage, root):
    if stage == "dpt":
        for seed in range(5):
            yield [PY, "gpu/dpt.py", "train", "--seed", str(seed)]
        yield [PY, "gpu/dpt.py", "summarize"]
    elif stage in ("open-models", "finetune"):
        yield from text_jobs(stage, root)
    elif stage == "boxinggym":
        yield from boxing_jobs(root)
    elif stage == "discoveryworld":
        yield from discovery_jobs(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all", "smoke"))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--plan", action="store_true", help="print commands without executing them")
    args = parser.parse_args()
    root = args.runs.resolve()
    env = dict(os.environ, PATH=str(Path(PY).parent) + os.pathsep + os.environ["PATH"],
               PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1", WANDB_MODE="disabled",
               ICRL_RUN_ROOT=str(root), ICRL_MANIFESTS_ROOT=str(root / "manifests"),
               ICRL_DATA_ROOT=str(root / "cache"), VLLM_WORKER_MULTIPROC_METHOD="spawn", MPLBACKEND="Agg")
    for key, folder in (("BOXING_GYM_ROOT", "boxing-gym"), ("DISCOVERYWORLD_ROOT", "discoveryworld")):
        env.setdefault(key, str(ROOT / ".benchmarks" / folder))
    stages = STAGES if args.stage == "all" else (args.stage,)
    if not args.plan and args.stage != "smoke":
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use smoke for the CPU check.")
        for path in (ROOT / "manifests").glob("**/*.json"):
            dest = root / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                # Regeneration updates timestamps in index.json. LOCK.json pins the splits.
                if path.name != "index.json" and json.loads(dest.read_bytes()) != json.loads(path.read_bytes()):
                    raise SystemExit(f"Run directory contains a different manifest: {dest}")
            else:
                shutil.copyfile(path, dest)
    for stage in stages:
        commands = [[PY, "gpu/smoke.py"]] if stage == "smoke" else jobs(stage, root)
        for command in commands:
            print(shlex.join(map(str, command)), flush=True)
            if not args.plan:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
                if stage == "boxinggym" and "DONE_test2" in command:
                    Path(command[command.index("--out") + 1], "DONE_test2").touch()


if __name__ == "__main__":
    main()
