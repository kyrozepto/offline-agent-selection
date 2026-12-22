"""SFT datasets of the controlled pool (E2): recipes chosen to span the belief-sharpening axis.

``sft_infogain``     episodes of the Bayes info-gain expert (prior q = 0.05) + the exact MAP answer: teaches
                     collection *and* use.
``sft_greedy``       episodes of the MAP-confirming expert with 20 % uniform actions (~ the organism's
                     dpt_learners): exploit-heavy contexts, the trap while the common hypothesis is MAP.
``sft_answer_only``  uniform public-logger histories (lengths T/4, T/2, T) -> the exact MAP answer only: the
                     offline objective itself (no action is ever supervised).

Every recipe trains at q = 0.05 on the ``train`` split of each environment. The seed draws the task subset,
the experts' / logger's randomness and the example order, so seeds are independent replications.
Rows are base-style transcripts with the character offset of every supervised label (render.episode_text),
so the training context is byte-identical to the evaluation prompt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..tasks.manifests import load_tasks, write_manifests
from ..utils.io import read_jsonl, write_jsonl
from ..utils.seeding import rng_from_keys
from .agents import reference_agent
from .config import compose_llm, offline_lengths
from .render import Episode, Renderer
from .rollout import Q_TRAIN, Runner, logger_actions, sample_from_logprobs

RECIPES = {
    "sft_infogain": {"expert": "bayes_infogain_q0.05", "supervise": "all"},
    "sft_greedy": {"expert": "bayes_greedy_q0.05_e0.2", "supervise": "all"},
    "sft_answer_only": {"expert": "uniform", "supervise": "answer"},
}


def _expert_rollout(tasks, expert_name: str, seed: int, stream: str):
    agent = reference_agent(expert_name)
    runner = Runner(tasks)
    st = runner.new_state()
    idx = np.arange(len(tasks))
    rng = rng_from_keys("sft-policy", stream, seed)
    for _ in range(tasks.budget):
        lp = agent.action_logprobs(tasks, st.eps, idx, st.counts)
        runner.execute(st, sample_from_logprobs(lp, rng.random(len(tasks))), True)
    return st


def build_rows(env: str, recipe: str, seed: int, n_tasks: int | None = None, overrides: list[str] = ()) -> list[dict]:
    if recipe not in RECIPES:
        raise KeyError(f"unknown SFT recipe {recipe!r}; have {sorted(RECIPES)}")
    cfg = compose_llm(env, list(overrides))
    fam = cfg["family"]
    write_manifests(fam, ["train"])
    tasks = load_tasks(fam, "train")
    order = rng_from_keys("sft-tasks", env, recipe, seed).permutation(len(tasks))
    if n_tasks:
        order = order[: int(n_tasks)]
    tasks = tasks.subset(np.sort(order))
    spec = RECIPES[recipe]
    renderer = Renderer("base")
    rows = []
    if spec["supervise"] == "all":
        st = _expert_rollout(tasks, spec["expert"], seed, f"{env}/{recipe}")
        answers = np.argmax(tasks.bayes_answer(Q_TRAIN, st.counts), axis=1)
        for i in range(len(tasks)):
            text, marks = renderer.episode_text(tasks, i, st.eps[i], int(answers[i]))
            rows.append({"env": env, "task_id": str(tasks.task_ids[i]), "text": text, "marks": marks, "regime": int(tasks.regime[i])})
    else:
        lengths = offline_lengths(cfg)
        acts = logger_actions(tasks, max(lengths), stream=f"sft/{recipe}/s{seed}")
        pick = rng_from_keys("sft-length", env, recipe, seed).integers(len(lengths), size=len(tasks))
        runner = Runner(tasks)
        st = runner.new_state()
        for t in range(max(lengths)):
            runner.execute(st, acts[:, t], True)
        for i in range(len(tasks)):
            L = lengths[int(pick[i])]
            ep = Episode(st.eps[i].steps[:L])
            counts = np.zeros((1, tasks.n_actions, tasks.n_obs), dtype=int)
            for a, o, _ in ep.steps:
                counts[0, a, o] += 1
            y = int(np.argmax(tasks.subset([i]).bayes_answer(Q_TRAIN, counts), axis=1)[0])
            prompt = renderer.render(tasks, i, ep, "answer")
            label = renderer.label_text(renderer_labels(tasks, i)[y])
            rows.append({"env": env, "task_id": str(tasks.task_ids[i]), "text": prompt + label,
                         "marks": [[len(prompt), label]], "regime": int(tasks.regime[i])})
    return rows


def renderer_labels(tasks, i: int) -> list[str]:
    from .render import option_labels

    return option_labels(tasks, i)[1]


def dataset_path(data_root: Path, recipe: str, seed: int) -> Path:
    return Path(data_root) / "llm_sft" / f"{recipe}__s{seed}.jsonl"


def build_dataset(recipe: str, seed: int, envs: list[str], data_root: Path, n_tasks: int | None = None,
                  rebuild: bool = False) -> Path:
    path = dataset_path(data_root, recipe, seed)
    if path.exists() and not rebuild:
        return path
    rows = []
    for env in envs:
        rows += build_rows(env, recipe, seed, n_tasks)
    rng = rng_from_keys("sft-order", recipe, seed)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    write_jsonl(rows, path)
    return path


def load_dataset(path: Path) -> list[dict]:
    return read_jsonl(path)
