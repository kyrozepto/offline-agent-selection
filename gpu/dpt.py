"""Train and evaluate the six DPT recipes, then aggregate the paper's contrasts."""
import argparse
from pathlib import Path

from icrl_misrank.analysis.dpt import run_analysis
from icrl_misrank.eval.evaluate import evaluate_run
from icrl_misrank.eval.logger_sweep import sweep_run
from icrl_misrank.eval.monitor import make_monitor
from icrl_misrank.tasks.manifests import write_manifests
from icrl_misrank.train.runner import run_training
from icrl_misrank.utils.config import load_config
from icrl_misrank.utils.device import get_device
from icrl_misrank.utils.platform import default_run_root

RECIPES = {"bandit": ("dpt_bandit", "dpt_bandit_random", "dpt_bandit_learners"),
           "darkroom": ("dpt_darkroom", "dpt_darkroom_episodic", "dpt_darkroom_learners")}


def config(family, method, seed, overrides=()):
    return load_config([Path("configs/base.yaml"), Path(f"configs/families/{family}.yaml"),
                        Path(f"configs/methods/{method}.yaml")], [f"seed={seed}", *overrides])


def train(family, method, seed):
    cfg = config(family, method, seed)
    root = default_run_root()
    write_manifests(cfg["family"])
    monitor = make_monitor(cfg, get_device(cfg["device"]))
    run = run_training(cfg, run_root=root, monitor=monitor)
    evaluate_run(cfg, run, phase="final", parts=("select", "A", "C"), run_root=root)
    if family == "darkroom":
        sweep_run(cfg, ["random", "qlearner", "mix"], root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "summarize"])
    parser.add_argument("--seed", type=int, choices=range(5))
    args = parser.parse_args()
    if args.stage == "train":
        if args.seed is None:
            parser.error("train requires --seed")
        for family, methods in RECIPES.items():
            for method in methods:
                train(family, method, args.seed)
    else:
        run_analysis(default_run_root())
