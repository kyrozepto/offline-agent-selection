"""Small CPU training and rollout check. Never reads the locked test splits."""
import os
import tempfile
from pathlib import Path

import torch

from dpt import config, evaluate_run, run_training, write_manifests
from icrl_misrank.llm.config import compose_llm
from icrl_misrank.llm.evaluate import evaluate_candidate
from icrl_misrank.llm.zoo import build_agent, build_backend, find_candidate


def smoke(root):
    os.environ.update(ICRL_MANIFESTS_ROOT=str(root / "manifests"), ICRL_DATA_ROOT=str(root / "data"),
                      ICRL_RUN_ROOT=str(root), WANDB_MODE="disabled")
    torch.set_num_threads(1)
    for family in ("bandit", "darkroom"):
        cfg = config(family, "dpt_" + family, 0, [
            "device=cpu", "eval.device=cpu", "eval.max_tasks=8",
            "method.model.n_embd=32", "method.model.n_layer=2", "method.model.n_head=2",
            "method.train.steps=8", "method.train.batch_size=8", "family.splits.train.n=64",
            "family.splits.valid.n=16", "family.splits.valid_id.n=16", "family.protocols.selection.n_tasks=16"])
        write_manifests(cfg["family"], ["train", "valid", "valid_id", "pilot_q05", "pilot_q50", "pilot_q95"])
        run = run_training(cfg, run_root=root)
        out = evaluate_run(cfg, run, phase="pilot", parts=("select", "A", "C"), run_root=root)
        for file in ("selection_tasks.csv.gz", "A.csv.gz", "C.csv.gz"):
            if not (out / file).is_file():
                raise RuntimeError(f"Missing {file}")
    print("DPT training and evaluation passed.", flush=True)
    spec = find_candidate("lean", "qwen3-1.7b")
    backend = build_backend(spec, "fake")
    for env in ("clinic", "text_bandit", "faultloc"):
        cfg = compose_llm(env, ["llm.eval.selection.n_tasks=6"])
        evaluate_candidate(cfg, build_agent(spec, backend), backend, root / env,
                           "pilot", parts=("valid",), run_root=root)
    print("Text validation passed with the deterministic test backend.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
