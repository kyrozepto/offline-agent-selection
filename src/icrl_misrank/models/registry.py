"""Build models from configs and save/load self-describing checkpoints."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import torch

from ..envs import make_family
from ..utils.platform import git_commit
from .dpt import DPT


def model_spec(cfg: dict) -> dict:
    """Everything needed to rebuild the network, independent of the run config."""
    method = cfg["method"]
    fam_cfg = cfg["family"]
    family = make_family(fam_cfg)
    m = method.get("model", {}) or {}
    kind = method["kind"]
    if kind == "dpt":
        data = fam_cfg["data"]["dpt"]
        max_ctx = int(m.get("max_context") or data.get("horizon") or data.get("context_len"))
        return {"kind": "dpt", "state_dim": int(family.state_dim), "action_dim": int(family.action_dim),
                "max_context": max_ctx, "n_embd": int(m.get("n_embd", 128)), "n_layer": int(m.get("n_layer", 4)),
                "n_head": int(m.get("n_head", 4)), "dropout": float(m.get("dropout", 0.0))}
    raise ValueError(f"Unknown method kind {kind!r}")


def build_from_spec(spec: dict) -> torch.nn.Module:
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "dpt":
        return DPT(**spec)
    raise ValueError(f"Unknown model kind {kind!r}")


def build_model(cfg: dict) -> tuple[torch.nn.Module, dict]:
    spec = model_spec(cfg)
    return build_from_spec(spec), spec


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path: str | Path, model: torch.nn.Module, spec: dict, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "spec": spec,
        "meta": {**meta, "git_commit": git_commit(),
                 "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_from_spec(payload["spec"])
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, payload
