"""Resumable training runner shared by all methods.

Run directory layout::

    <run_root>/<experiment>/<family>__<method>__s<seed>/
        config.yaml   spec.json   summary.json   metrics.jsonl   DONE
        checkpoints/ckpt_025.pt  ckpt_050.pt  ckpt_100.pt     # selection candidates
        latest.pt                                             # resume state (model + optimiser + RNG)

Pre-emption safety: ``latest.pt`` is rewritten atomically every
``save_every`` steps; restarting the same command resumes from it and keeps
the same W&B run. A finished run (``DONE`` present) is skipped.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..data.datasets import dataset_hash, get_dataset
from ..models.registry import build_model, count_parameters, save_checkpoint
from ..utils.config import config_hash, dump_yaml
from ..utils.device import autocast, configure_backends, get_device, peak_memory_gb, resolve_precision
from ..utils.io import write_json
from ..utils.ledger import GpuLedger
from ..utils.platform import default_run_root
from ..utils.seeding import seed_everything
from ..utils.tracking import Tracker
from .objectives import OBJECTIVES, lr_at


def run_name(cfg: dict) -> str:
    return f"{cfg['family']['name']}__{cfg['method']['name']}__s{int(cfg['seed'])}"


def run_dir_for(cfg: dict, run_root: str | Path | None = None) -> Path:
    root = Path(run_root) if run_root else default_run_root()
    return root / cfg.get("experiment", "dev") / run_name(cfg)


def checkpoint_name(fraction: float) -> str:
    return f"ckpt_{int(round(fraction * 100)):03d}.pt"


def checkpoint_paths(run_dir: Path, cfg: dict) -> dict[float, Path]:
    fracs = cfg["method"]["train"].get("checkpoint_fractions", [0.25, 0.5, 1.0])
    return {float(f): run_dir / "checkpoints" / checkpoint_name(f) for f in fracs}


def run_training(cfg: dict, run_root: str | Path | None = None, data_root: str | Path | None = None,
                 monitor=None, force: bool = False) -> Path:
    run_root = Path(run_root) if run_root else default_run_root()
    run_dir = run_dir_for(cfg, run_root)
    if (run_dir / "DONE").exists() and not force:
        print(f"[train] {run_dir} already finished; skipping")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, run_dir / "config.yaml")

    seed = int(cfg["seed"])
    seed_everything(seed, bool(cfg.get("deterministic", True)))
    device = get_device(cfg.get("device", "auto"))
    configure_backends(bool(cfg.get("allow_tf32", False)))
    precision = resolve_precision(cfg.get("precision", "fp32"), device)
    method, family = cfg["method"], cfg["family"]
    tcfg = method["train"]

    train_data = get_dataset(cfg, "train", data_root)
    valid_split = tcfg.get("valid_split", "valid_id")
    valid_data = get_dataset(cfg, valid_split, data_root)
    hashes = {"train": dataset_hash(cfg, "train", data_root), valid_split: dataset_hash(cfg, valid_split, data_root)}

    model, spec = build_model(cfg)
    model.to(device)
    write_json(spec, run_dir / "spec.json")
    n_params = count_parameters(model)
    key = (method["kind"], family["kind"])
    if key not in OBJECTIVES:
        raise ValueError(f"No objective for method {key[0]!r} on family {key[1]!r}")
    objective = OBJECTIVES[key](train_data, valid_data, cfg, device)

    steps_per_epoch = objective.sampler.steps_per_epoch
    total = int(tcfg.get("steps") or int(tcfg["epochs"]) * steps_per_epoch)
    ckpts = checkpoint_paths(run_dir, cfg)
    ckpt_steps = {max(1, int(round(f * total))): (f, p) for f, p in ckpts.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]),
                            weight_decay=float(tcfg.get("weight_decay", 1e-4)),
                            betas=tuple(tcfg.get("betas", (0.9, 0.999))))
    fwd_model = torch.compile(model) if cfg.get("compile", False) else model

    start = 0
    latest = run_dir / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"])
        opt.load_state_dict(state["optim_state"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = int(state["step"])
        print(f"[train] resuming {run_dir.name} from step {start}/{total}")

    meta = {"run_name": run_dir.name, "seed": seed, "family": family["name"], "method": method["name"],
            "total_steps": total, "data_sha256": hashes, "cfg_hash": config_hash(cfg)}
    tracker = Tracker(cfg, job_type="train", name=run_dir.name, run_dir=run_dir,
                      group=f"{cfg.get('experiment', 'dev')}/train",
                      tags=[family["name"], method["name"], f"seed{seed}"])
    tracker.summary(n_params=n_params, total_steps=total, steps_per_epoch=steps_per_epoch,
                    n_train_samples=objective.n_train, precision=precision)
    print(f"[train] {run_dir.name}: {n_params/1e6:.2f}M params, {total} steps "
          f"({steps_per_epoch}/epoch), device={device}, precision={precision}")

    log_every = int(tcfg.get("log_every", 50))
    eval_every = int(tcfg.get("eval_every", 500))
    save_every = int(tcfg.get("save_every", 1000))
    monitor_every = int(tcfg.get("monitor_every", 0))
    grad_clip = tcfg.get("grad_clip")
    base_lr, warmup = float(tcfg["lr"]), int(tcfg.get("warmup_steps", 0))
    schedule = tcfg.get("lr_schedule", "constant")

    def save_latest(step: int) -> None:
        tmp = latest.with_suffix(".tmp")
        torch.save({"model_state": model.state_dict(), "optim_state": opt.state_dict(), "step": step,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, tmp)
        tmp.replace(latest)

    model.train()
    t_window, n_window = time.time(), 0
    t_start = time.time()
    status = 1
    # On failure we deliberately do NOT rewrite latest.pt: the last periodic save is the
    # resume point (a non-finite step would otherwise poison it).
    with GpuLedger(run_root, job="train", run_name=run_dir.name, cfg_hash=meta["cfg_hash"],
                   extra={"experiment": cfg.get("experiment", "dev")}):
        try:
            for step in range(start, total):
                lr = lr_at(step, base_lr, warmup, total, schedule)
                for g in opt.param_groups:
                    g["lr"] = lr
                batch = objective.batch(step)
                with autocast(device, precision):
                    loss, extra = objective.loss(fwd_model, batch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip) if grad_clip else float("inf"))
                opt.step()
                n_window += 1
                done = step + 1
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {done}")
                if done % log_every == 0 or done == total:
                    dt = time.time() - t_window
                    tracker.log({"train/loss": loss.item(), "train/lr": lr, "train/grad_norm": float(gnorm),
                                 "perf/steps_per_s": n_window / max(dt, 1e-9),
                                 "perf/tokens_per_s": n_window * objective.tokens_per_batch / max(dt, 1e-9),
                                 "perf/peak_mem_gb": peak_memory_gb(device),
                                 "epoch": done / steps_per_epoch, **extra}, step=done)
                    t_window, n_window = time.time(), 0
                if done % eval_every == 0 or done == total or done in ckpt_steps:
                    model.eval()
                    tracker.log(objective.validate(model), step=done)
                    if monitor is not None and (done in ckpt_steps or (monitor_every and done % monitor_every == 0)):
                        tracker.log(monitor(model, done), step=done)
                    model.train()
                if done in ckpt_steps:
                    frac, path = ckpt_steps[done]
                    save_checkpoint(path, model, spec, {**meta, "step": done, "fraction": frac})
                if done % save_every == 0:
                    save_latest(done)

            wall = time.time() - t_start
            summary = {**meta, "n_params": n_params, "wall_seconds": round(wall, 1),
                       "steps_trained_this_session": total - start, "precision": precision,
                       "peak_mem_gb": peak_memory_gb(device), "device": str(device),
                       "checkpoints": {f"{f:.2f}": str(p.relative_to(run_dir)) for f, p in ckpts.items()}}
            write_json(summary, run_dir / "summary.json")
            tracker.summary(wall_seconds=summary["wall_seconds"], peak_mem_gb=summary["peak_mem_gb"])
            if cfg.get("tracking", {}).get("log_checkpoints", True):
                # Upload the selection candidates so Kaggle/Colab sessions can share them.
                tracker.log_artifact([p for p in ckpts.values() if p.exists()] + [run_dir / "config.yaml"],
                                     name=artifact_name(cfg), type_="model", aliases=["latest"],
                                     metadata={k: v for k, v in summary.items() if k != "checkpoints"})
            status = 0
        finally:
            tracker.finish(exit_code=status)

    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    if latest.exists():
        latest.unlink()
    return run_dir


def artifact_name(cfg: dict) -> str:
    raw = f"ckpt-{cfg.get('experiment', 'dev')}-{run_name(cfg)}"
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in raw)
