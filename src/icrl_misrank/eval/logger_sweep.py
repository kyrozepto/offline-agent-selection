"""Dark Room Protocol B under other public loggers, on the validation tasks of the selection test.

``search``    the protocol's systematic-search logger (control: reproduces selection_tasks.csv.gz);
``random``    uniform actions;
``qlearner``  the first 10 episodes of the tabular Q-learning teachers (the learners recipe's training distribution);
``mix``       each task-episode independently one search tour or one uniform episode.

Only validation tasks are used. Output: ``<run_root>/<out_experiment>/<run_name>/<logger>.csv.gz``, one frame per
checkpoint, with the columns of Protocol B (``offline_loss_E<e>``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.teachers import learning_histories
from ..envs.darkroom import N_ACTIONS, DarkroomTasks
from ..tasks.manifests import load_tasks
from ..train.runner import checkpoint_paths, run_dir_for, run_name
from ..utils.io import save_table
from ..utils.device import get_device
from ..utils.ledger import GpuLedger
from ..utils.platform import default_run_root
from ..utils.seeding import stream_uniforms
from .factory import learned_agent
from .protocols import _dr_runner, darkroom_protocol_b
from .tables import task_frame

LOGGERS = ("search", "random", "qlearner", "mix")


def _uniform_table(tasks: DarkroomTasks, E: int, H: int, stream: str) -> np.ndarray:
    u = stream_uniforms(tasks.task_seeds, stream, (E, H))
    return np.minimum((u * N_ACTIONS).astype(np.int64), N_ACTIONS - 1)


def _search_table(tasks: DarkroomTasks, agent, pcfg: dict, E: int, H: int) -> np.ndarray:
    """The search logger's executed actions: tours are open-loop per episode, so they replay exactly."""
    runner = _dr_runner(tasks, agent, pcfg)
    st = runner.new_state()
    for _ in range(E):
        runner.run_episode(st, "search", True, "sweep/search")
    return st.vis_actions[:, : E * H].reshape(len(tasks), E, H)


def logger_table(cfg: dict, tasks: DarkroomTasks, agent, logger: str) -> np.ndarray:
    """[B, E, H] open-loop actions of a public logger; no candidate influences them."""
    pcfg = cfg["family"]["protocols"]
    E, H = int(pcfg["episodes"]), tasks.family.episode_len
    if logger == "random":
        return _uniform_table(tasks, E, H, "sweep/random")
    if logger == "qlearner":
        hist = learning_histories(tasks, E, cfg["family"]["data"]["ad"]["teachers"], stream_prefix="sweep/")
        return np.asarray(hist["actions"], dtype=np.int64).reshape(len(tasks), E, H)
    if logger == "mix":
        pick_search = stream_uniforms(tasks.task_seeds, "sweep/mix/pick", (E,)) < 0.5
        return np.where(pick_search[:, :, None], _search_table(tasks, agent, pcfg, E, H),
                        _uniform_table(tasks, E, H, "sweep/mix/random"))
    raise ValueError(f"unknown logger {logger!r}")


def protocol_b_logger(cfg: dict, tasks: DarkroomTasks, agent, logger: str) -> dict[str, np.ndarray]:
    pcfg = cfg["family"]["protocols"]
    if logger == "search":
        return darkroom_protocol_b(tasks, agent, pcfg)
    table = logger_table(cfg, tasks, agent, logger)
    n_mc = int(pcfg.get("continuation_samples", 8))
    runner = _dr_runner(tasks, agent, pcfg)
    runner.replay_actions = table
    state = runner.new_state()
    out = {}
    lengths = sorted(int(k) for k in pcfg["offline_episodes"])
    for e in range(max(lengths)):
        runner.run_episode(state, "replay", True, "sweep/logger")
        if e + 1 in lengths:
            value = runner.continuation_value(state, f"B/cont{e + 1}", n_mc)
            out[f"offline_loss_E{e + 1}"] = runner.normalised_deficit(value)
    return out


def sweep_run(cfg: dict, loggers: list[str], run_root: str | Path | None = None, out_experiment: str = "logger_sweep_dpt",
              device: str | None = None, force: bool = False) -> Path:
    if cfg["family"]["kind"] != "darkroom":
        raise ValueError("the DPT logger sweep is defined for Dark Room only")
    root = Path(run_root) if run_root else default_run_root()
    src = run_dir_for(cfg, root)
    out = root / out_experiment / run_name(cfg)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = {f: p for f, p in checkpoint_paths(src, cfg).items() if p.exists()}
    if len(ckpts) != 3:
        raise FileNotFoundError(f"expected 3 checkpoints under {src}/checkpoints, found {sorted(ckpts)}")
    dev = get_device(device or cfg.get("eval", {}).get("device", "auto"))
    scfg = cfg["family"]["protocols"]["selection"]
    tasks = load_tasks(cfg["family"], scfg["split"], limit=int(scfg.get("n_tasks", 1000)))
    with GpuLedger(root, job="logger-sweep-dpt", run_name=run_name(cfg)):
        for logger in loggers:
            path = out / f"{logger}.csv.gz"
            if path.exists() and not force:
                continue
            frames = []
            for frac, ckpt in sorted(ckpts.items()):
                agent = learned_agent(cfg, ckpt, dev)
                frames.append(task_frame(tasks, protocol_b_logger(cfg, tasks, agent, logger), checkpoint=frac,
                                         split=scfg["split"], logger=logger))
            save_table(pd.concat(frames, ignore_index=True), path)
    (out / "DONE").write_text("ok")
    return out
