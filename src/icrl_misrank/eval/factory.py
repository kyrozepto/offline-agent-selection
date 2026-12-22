"""Wrap DPT checkpoints for online and offline evaluation."""
from pathlib import Path

import torch

from ..agents.bandit_agents import DPTBanditAgent
from ..agents.darkroom_agents import DPTDarkroomAgent
from ..models.registry import load_checkpoint


def is_bandit(cfg: dict) -> bool:
    return cfg["family"]["kind"] in ("bandit", "anchor_bandit")


def learned_agent(cfg: dict, ckpt_path: str | Path, device: str | torch.device = "cpu",
                  temperature: float | None = None, name: str | None = None, **prior_kwargs):
    model, payload = load_checkpoint(ckpt_path, device)
    return agent_from_model(cfg, model, payload["spec"]["kind"], device, temperature,
                            name or f"{cfg['method']['name']}@{Path(ckpt_path).stem}", **prior_kwargs)


def agent_from_model(cfg: dict, model: torch.nn.Module, kind: str, device: str | torch.device = "cpu",
                     temperature: float | None = None, name: str | None = None, **prior_kwargs):
    """Wrap an in-memory network as an agent (used by checkpoints and the training monitor)."""
    acfg = cfg["method"].get("agent", {}) or {}
    tau = float(temperature if temperature is not None else acfg.get("temperature", 1.0))
    max_batch = int(cfg.get("eval", {}).get("batch_tasks", 1000))
    label = name or cfg["method"]["name"]
    if kind == "dpt":
        if is_bandit(cfg):
            return DPTBanditAgent(model, device, temperature=tau, max_batch=max_batch, name=label)
        return DPTDarkroomAgent(model, device, temperature=tau, name=label)
    raise ValueError(f"Unknown checkpoint kind {kind!r}")
