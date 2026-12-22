"""Select and evaluate DPT checkpoints on paired tasks."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..tasks.manifests import DEFAULT_PROTOCOL, load_tasks, verify_lock
from ..train.runner import checkpoint_paths, run_name
from ..utils.config import config_hash
from ..utils.device import get_device
from ..utils.hashing import sha256_text_file
from ..utils.io import read_json, save_arrays, save_table, write_json
from ..utils.ledger import GpuLedger, record_test_access
from ..utils.platform import default_run_root
from ..utils.tracking import Tracker, eval_artifact_name, result_files
from . import protocols as P
from .factory import learned_agent
from .selection import run_selection
from .tables import branch_frames, task_frame

def max_tasks(cfg: dict) -> int | None:
    """Debug/smoke limit on tasks per split (``eval.max_tasks``); never set for reported runs."""
    value = (cfg.get("eval") or {}).get("max_tasks")
    return int(value) if value else None


DEFAULT_PARTS = ("select", "A", "C")


def phase_splits(cfg: dict, phase: str) -> list[str]:
    p = cfg["family"]["protocols"]
    return list(p["test_splits"] if phase == "final" else p["pilot_splits"])


def guard_final(cfg: dict, splits: list[str], run_root: Path, who: str, allow_protocol_change: bool = False) -> None:
    for split in splits:
        verify_lock(cfg["family"], split, DEFAULT_PROTOCOL, allow_protocol_change)
        prev = record_test_access(run_root, key=f"{cfg['family']['name']}/{split}/{who}",
                                  info={"family": cfg["family"]["name"], "split": split, "who": who,
                                        "protocol_sha256": sha256_text_file(DEFAULT_PROTOCOL)})
        if prev:
            print(f"[eval] WARNING: {who} has accessed final split {split} {prev} time(s) before "
                  f"(recorded in the test-access ledger)")


def evaluate_run(cfg: dict, run_dir: str | Path, phase: str = "pilot", parts=DEFAULT_PARTS,
                 run_root: str | Path | None = None, device: str | None = None,
                 allow_protocol_change: bool = False, force: bool = False) -> Path:
    run_dir = Path(run_dir)
    run_root = Path(run_root) if run_root else default_run_root()
    out = run_dir / "eval" / phase
    if (out / "DONE").exists() and not force:
        print(f"[eval] {out} already finished; skipping")
        return out
    out.mkdir(parents=True, exist_ok=True)
    dev = get_device(device or cfg.get("eval", {}).get("device", "auto"))
    ckpts = {f: p for f, p in checkpoint_paths(run_dir, cfg).items() if p.exists()}
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints under {run_dir}/checkpoints")
    splits = phase_splits(cfg, phase)
    name = run_name(cfg)
    kind = cfg["family"]["kind"]
    if kind.startswith("anchor"):
        # Benchmark anchors only check that the reproduction learns: online (A) and, for
        # bandits, supplied-evidence (B) performance of every checkpoint vs the public baselines.
        parts = tuple(p for p in parts if p in (("A", "B") if kind == "anchor_bandit" else ("A",)))
    if phase == "final":
        guard_final(cfg, splits, run_root, who=name, allow_protocol_change=allow_protocol_change)
    ids = {"family": cfg["family"]["name"], "method": cfg["method"]["name"], "seed": int(cfg["seed"]), "phase": phase}
    tracker = Tracker(cfg, job_type=f"eval-{phase}", name=f"eval-{phase}-{name}", run_dir=out,
                      group=f"{cfg.get('experiment', 'dev')}/eval-{phase}",
                      tags=[cfg["family"]["name"], cfg["method"]["name"], f"seed{cfg['seed']}", phase])
    t0 = time.time()
    status = 1
    with GpuLedger(run_root, job=f"eval-{phase}", run_name=name, cfg_hash=config_hash(cfg)):
        try:
            sel_path = out / "selection.json"
            if "select" in parts:
                sel = read_json(sel_path) if sel_path.exists() and not force else run_selection(cfg, ckpts, dev, out)
                tracker.summary(**{f"select/{k}": v for k, v in sel.items() if k.endswith("selected")})
                for frac, s in sel["scores"].items():
                    tracker.log({f"select/offline_{frac}": s["offline"], f"select/online_{frac}": s["online"]})
            else:
                sel = read_json(sel_path) if sel_path.exists() else None

            frames = {"A": [], "B": [], "C": [], "dose": [], "own_action": []}
            for split in splits:
                tasks = load_tasks(cfg["family"], split, limit=max_tasks(cfg))
                q = cfg["family"]["splits"][split].get("q")
                for frac, path in sorted(ckpts.items()):
                    agent = learned_agent(cfg, path, dev)
                    tag = dict(ids, checkpoint=frac, split=split, q=q, agent=agent.name)
                    if "A" in parts:
                        probes = cfg["family"]["kind"] not in ("bandit", "anchor_bandit")
                        m, curve = P.protocol_a(cfg, tasks, agent, stream="A", **({"episode_probes": True} if probes else {}))
                        frames["A"].append(task_frame(tasks, m, **tag))
                        if curve is not None:
                            save_arrays(out / "curves" / f"A__{split}__ckpt{int(round(frac * 100)):03d}.npz",
                                        {"probe": curve, "task_id": tasks.task_ids.astype("U")})
                        tracker.log({f"A/{split}/ckpt{frac:.2f}/terminal_loss": float(np.mean(m["terminal_loss"]))})
                if "C" in parts and sel is not None and cfg["family"]["kind"] in ("bandit", "darkroom"):
                    for role in ("offline_selected", "online_selected"):
                        frac = float(sel[role])
                        if role == "online_selected" and frac == float(sel["offline_selected"]):
                            continue  # same checkpoint: identical rollouts
                        agent = learned_agent(cfg, ckpts[frac], dev)
                        tag = dict(ids, checkpoint=frac, split=split, q=q, agent=agent.name, selected_by=role)
                        frames["C"].append(branch_frames(tasks, P.protocol_c(cfg, tasks, agent), **tag))
            for key, fr in frames.items():
                if fr:
                    df = pd.concat(fr, ignore_index=True)
                    save_table(df, out / f"{key}.csv.gz")

            (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
            tracker.log_artifact(result_files(out), name=eval_artifact_name(cfg.get("experiment", "dev"), name, phase),
                                 type_="eval", aliases=["latest"])
            status = 0
        finally:
            tracker.summary(eval_seconds=round(time.time() - t0, 1))
            tracker.finish(exit_code=status)
    return out
