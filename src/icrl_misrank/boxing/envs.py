"""The BoxingGym environments of the study (protocol/boxinggym, docs/16) and their parameters.

``spec(name)`` imports BoxingGym lazily, so this module loads without PyMC. BoxingGym must be importable as
``src.boxing_gym`` (its checkout root on ``sys.path``); ``add_root`` does that from ``BOXING_GYM_ROOT`` or a path.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

# name: (module, env class, direct goal class, env_params from conf/envs/<name>_direct.yaml at the pinned commit)
SPECS = {
    "location_finding": ("location_finding", "Signal", "DirectGoal", {"num_sources": 3, "dim": 2}),
    "hyperbolic_temporal_discount": ("hyperbolic_temporal_discount", "TemporalDiscount", "DirectGoal",
                                     {"epsilon": 0.01, "k_mean": -4.25, "k_std": 0.5, "alpha_scale": 2}),
    "death_process": ("death_process", "DeathProcess", "DirectDeath", {"N": 50, "mu": 1, "sigma": 1, "lower_bound": 0}),
    "irt": ("irt", "IRT", "DirectCorrectness", {"num_students": 6, "num_questions": 6, "mode": "2pl"}),
    "survival": ("survival_analysis", "SurvivalAnalysis", "DirectGoal", {"num_patients": 100, "time_upper_bound": 10}),
    "dugongs": ("dugongs", "Dugongs", "DirectGoal",
                {"lower_limit": 0, "upper_limit": 5, "alpha": 2, "beta": 1.5, "lambda_": 0.4}),
    "peregrines": ("peregrines", "Peregrines", "DirectGoal",
                   {"lower_limit": 0, "upper_limit": 5, "alpha": 4.5, "beta1": 1.2, "beta2": 0.07, "beta3": -0.24}),
    # excluded before any data (protocol Section 1); kept for the feasibility probe only
    "lotka_volterra": ("lotka_volterra", "LotkaVolterra", "DirectGoal",
                       {"prey_init": 40, "predator_init": 9, "alpha": 0.1, "beta": 0.02, "gamma": 0.4, "delta": 0.01,
                        "lower_limit": 0, "upper_limit": 50}),
}
# what each goal's evaluate_predictions returns first: "accuracy" (higher is better), "error" (1 - accuracy) or
# "mse"; the harness turns all three into a per-question error (0/1 or squared error)
SCORE_KIND = {"hyperbolic_temporal_discount": "accuracy", "survival": "accuracy", "irt": "error"}
# goals scored 0/1 (the swap answers the more probable outcome; the harness also asks for P(1) for a Brier score)
BINARY = {"hyperbolic_temporal_discount", "irt", "survival"}
ELIGIBLE = ["location_finding", "hyperbolic_temporal_discount", "death_process", "irt", "survival", "dugongs",
            "peregrines"]
# task seed ranges per split (seed = base + index); disjoint, so no task is reused across splits
SPLIT_BASE = {"pilot": 9_000, "valid": 1_000, "test": 2_000, "test2": 2_030, "test_shifted": 3_000, "train": 10_000,
              "replication": 5_000}       # replication: protocol/boxinggym/REPLICATION_PROTOCOL.md, up to 1000 tasks
# splits whose error values stay out of printed and written summaries (zoo protocol Section 3, DEVIATIONS D1/D4)
BLIND_SPLITS = {"test", "test2", "test_shifted", "replication"}


def add_root(root: str | Path | None = None) -> Path:
    root = Path(root or os.environ.get("BOXING_GYM_ROOT", "third_party/boxing-gym")).resolve()
    if not (root / "src" / "boxing_gym").is_dir():
        raise FileNotFoundError(f"no BoxingGym checkout at {root} (set BOXING_GYM_ROOT)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def seed_pymc() -> None:
    """Make BoxingGym's PyMC calls follow ``np.random.seed``.

    The environments call ``pm.draw``, ``pm.sample_prior_predictive`` and ``pm.sample`` without ``random_seed``, and
    PyMC then draws fresh OS entropy, so a task seed does not fix the parameters (dugongs, IRT, survival, peregrines)
    and the posterior is not reproducible. The patched calls take their seed from the global NumPy generator, which
    the harness seeds per task and per episode. Idempotent.
    """
    import numpy as np
    import pymc as pm

    if getattr(pm, "_icrl_seeded", False):
        return
    for fn in ("draw", "sample_prior_predictive", "sample"):
        orig = getattr(pm, fn)

        def wrapped(*args, _orig=orig, **kwargs):
            if kwargs.get("random_seed") is None:
                kwargs["random_seed"] = int(np.random.randint(2**31 - 1))
            return _orig(*args, **kwargs)

        wrapped.__wrapped__ = orig
        setattr(pm, fn, wrapped)
    pm._icrl_seeded = True


_FIXED_GOALS: dict = {}


def _death_goal_showing_time(base):
    """DirectDeath whose question states the query time.

    At the pinned commit ``DirectDeath.get_goal_eval_question`` builds the question with the time and then overwrites
    it with ``" Respond with a positive integer."``, so every question is identical and the agent cannot know when
    to predict. This subclass restores the intended question (both prior variants), with the same answers.
    """
    if "death_process" not in _FIXED_GOALS:
        class DirectDeathShowingTime(base):
            def get_goal_eval_question(self, include_prior):
                _, answer = super().get_goal_eval_question(include_prior)
                t = self.eval_points[self.eval_pointer - 1][0]
                q = (f"What is the number of infected individuals at time {t}?" if include_prior
                     else f"What is the output of the environment at input {t}?")
                return q + " Respond with a positive integer.", answer

        _FIXED_GOALS["death_process"] = DirectDeathShowingTime
    return _FIXED_GOALS["death_process"]


def spec(name: str, root: str | Path | None = None, fix_questions: bool = True):
    """(env class, goal class, params) for one environment.

    ``fix_questions`` restores the death-process query time (see ``_death_goal_showing_time``); the pilot ran
    without it (episodes recorded before the fix have no ``questions`` field).
    """
    add_root(root)
    seed_pymc()
    module, env_cls, goal_cls, params = SPECS[name]
    mod = importlib.import_module(f"src.boxing_gym.envs.{module}")
    goal = getattr(mod, goal_cls)
    if name == "death_process" and fix_questions:
        goal = _death_goal_showing_time(goal)
    return getattr(mod, env_cls), goal, dict(params)
