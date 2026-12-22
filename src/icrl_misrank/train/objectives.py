"""Batch samplers and losses for each method.

Each objective owns its dataset tensors (on the training device) and provides
``batch(step)``, ``loss(model, batch)`` and ``validate(model)``.

Batch order is a deterministic function of ``(seed, step)``: epoch ``e`` uses
the permutation ``rng_from_keys("train-order", seed, e)``, so a resumed run
sees exactly the batches it would have seen without interruption.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.seeding import rng_from_keys, seed_from_keys


class EpochSampler:
    def __init__(self, n: int, batch_size: int, seed: int) -> None:
        self.n = n
        self.batch_size = min(batch_size, n)
        self.seed = seed
        self.steps_per_epoch = max(1, n // self.batch_size)
        self._epoch = -1
        self._perm: np.ndarray | None = None

    def indices(self, step: int) -> np.ndarray:
        epoch, k = divmod(step, self.steps_per_epoch)
        if epoch != self._epoch:
            self._perm = rng_from_keys("train-order", self.seed, epoch).permutation(self.n)
            self._epoch = epoch
        return self._perm[k * self.batch_size:(k + 1) * self.batch_size]


def _torch_gen(seed: int, step: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed_from_keys("train-aug", seed, step) % (2**63 - 1))
    return g


def _to(x: np.ndarray, device, dtype) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class DPTBanditObjective:
    """DPT cross-entropy on optimal arms at every context prefix (bandits)."""

    def __init__(self, train: dict, valid: dict, cfg: dict, device: torch.device) -> None:
        tcfg = cfg["method"]["train"]
        self.device = device
        self.K = int(train["means"].shape[1])
        self.shuffle = bool(tcfg.get("shuffle_context", True))
        self.start_pos = 0 if cfg["method"]["model"].get("supervise_empty_context", True) else 1
        self.seed = int(cfg["seed"])
        self.data = {k: self._load(train, k) for k in ("actions", "rewards", "task_index", "descriptor", "label")}
        self.valid = {k: self._load(valid, k) for k in ("actions", "rewards", "task_index", "descriptor", "label")}
        self.sampler = EpochSampler(len(train["actions"]), int(tcfg["batch_size"]), self.seed)
        self.horizon = int(train["actions"].shape[1])

    def _load(self, d: dict, key: str) -> torch.Tensor:
        dtype = torch.long if key in ("actions", "task_index", "label") else torch.float32
        return _to(d[key], self.device, dtype)

    @property
    def n_train(self) -> int:
        return int(self.data["actions"].shape[0])

    @property
    def tokens_per_batch(self) -> int:
        return self.sampler.batch_size * (self.horizon + 1)

    def batch(self, step: int) -> dict:
        idx = _to(self.sampler.indices(step), self.device, torch.long)
        a, r = self.data["actions"][idx], self.data["rewards"][idx]
        ti = self.data["task_index"][idx]
        if self.shuffle:
            perm = torch.rand(a.shape, generator=_torch_gen(self.seed, step)).argsort(dim=1).to(self.device)
            a, r = a.gather(1, perm), r.gather(1, perm)
        return {"actions": a, "rewards": r, "desc": self.data["descriptor"][ti], "label": self.data["label"][ti]}

    def _logits(self, model, b: dict) -> torch.Tensor:
        B, H = b["actions"].shape
        states = b["desc"][:, None, :].expand(B, H, b["desc"].shape[1])
        return model(b["desc"], states, F.one_hot(b["actions"], self.K).float(), states, b["rewards"])

    def loss(self, model, b: dict) -> tuple[torch.Tensor, dict]:
        logits = self._logits(model, b)[:, self.start_pos:]
        target = b["label"][:, None].expand(-1, logits.shape[1])
        loss = F.cross_entropy(logits.reshape(-1, self.K), target.reshape(-1))
        return loss, {}

    @torch.no_grad()
    def validate(self, model, max_rows: int = 2000) -> dict:
        n = min(max_rows, int(self.valid["actions"].shape[0]))
        b = {"actions": self.valid["actions"][:n], "rewards": self.valid["rewards"][:n],
             "desc": self.valid["descriptor"][self.valid["task_index"][:n]],
             "label": self.valid["label"][self.valid["task_index"][:n]]}
        logits = self._logits(model, b)
        target = b["label"][:, None].expand(-1, logits.shape[1])
        ce = F.cross_entropy(logits.reshape(-1, self.K), target.reshape(-1), reduction="none").reshape(n, -1)
        return {"val/loss": ce[:, self.start_pos:].mean().item(), "val/loss_pos0": ce[:, 0].mean().item(),
                "val/loss_last": ce[:, -1].mean().item(),
                "val/acc_last": (logits[:, -1].argmax(-1) == b["label"]).float().mean().item()}


class DPTDarkroomObjective:
    """DPT cross-entropy on the expert action at a query state (Dark Room)."""

    def __init__(self, train: dict, valid: dict, cfg: dict, device: torch.device) -> None:
        tcfg = cfg["method"]["train"]
        self.device = device
        self.shuffle = bool(tcfg.get("shuffle_context", True))
        self.start_pos = 0 if cfg["method"]["model"].get("supervise_empty_context", True) else 1
        self.seed = int(cfg["seed"])
        keys = ("states", "actions", "next_states", "rewards", "query_states", "labels")
        self.data = {k: self._load(train, k) for k in keys}
        self.valid = {k: self._load(valid, k) for k in keys}
        self.n_q = int(train["labels"].shape[1])
        n = int(train["actions"].shape[0]) * self.n_q
        self.sampler = EpochSampler(n, int(tcfg["batch_size"]), self.seed)
        self.horizon = int(train["actions"].shape[1])

    def _load(self, d, key):
        dtype = torch.long if key in ("actions", "labels") else torch.float32
        return _to(d[key], self.device, dtype)

    @property
    def n_train(self) -> int:
        return self.sampler.n

    @property
    def tokens_per_batch(self) -> int:
        return self.sampler.batch_size * (self.horizon + 1)

    def _gather(self, d: dict, flat_idx: torch.Tensor, step: int | None) -> dict:
        i, j = flat_idx // self.n_q, flat_idx % self.n_q
        b = {k: d[k][i] for k in ("states", "actions", "next_states", "rewards")}
        b["query"] = d["query_states"][i, j]
        b["label"] = d["labels"][i, j]
        if step is not None and self.shuffle:
            B, H = b["actions"].shape
            perm = torch.rand((B, H), generator=_torch_gen(self.seed, step)).argsort(dim=1).to(self.device)
            for k in ("states", "next_states"):
                b[k] = b[k].gather(1, perm[:, :, None].expand(-1, -1, 2))
            b["actions"] = b["actions"].gather(1, perm)
            b["rewards"] = b["rewards"].gather(1, perm)
        return b

    def batch(self, step: int) -> dict:
        return self._gather(self.data, _to(self.sampler.indices(step), self.device, torch.long), step)

    def _logits(self, model, b):
        return model(b["query"], b["states"], F.one_hot(b["actions"], 5).float(), b["next_states"], b["rewards"])

    def loss(self, model, b):
        logits = self._logits(model, b)[:, self.start_pos:]
        target = b["label"][:, None].expand(-1, logits.shape[1])
        return F.cross_entropy(logits.reshape(-1, 5), target.reshape(-1)), {}

    @torch.no_grad()
    def validate(self, model, max_rows: int = 2000):
        n = min(max_rows, int(self.valid["actions"].shape[0]))
        b = self._gather(self.valid, torch.arange(n, device=self.device) * self.n_q, None)
        logits = self._logits(model, b)
        target = b["label"][:, None].expand(-1, logits.shape[1])
        ce = F.cross_entropy(logits.reshape(-1, 5), target.reshape(-1), reduction="none").reshape(n, -1)
        return {"val/loss": ce[:, self.start_pos:].mean().item(), "val/loss_pos0": ce[:, 0].mean().item(),
                "val/loss_last": ce[:, -1].mean().item(),
                "val/acc_last": (logits[:, -1].argmax(-1) == b["label"]).float().mean().item()}


OBJECTIVES = {
    ("dpt", "bandit"): DPTBanditObjective,
    ("dpt", "anchor_bandit"): DPTBanditObjective,
    ("dpt", "darkroom"): DPTDarkroomObjective,
    ("dpt", "anchor_darkroom"): DPTDarkroomObjective,
}


def lr_at(step: int, base_lr: float, warmup: int, total: int, schedule: str = "constant") -> float:
    if warmup and step < warmup:
        return base_lr * (step + 1) / warmup
    if schedule == "cosine":
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * base_lr * (1 + math.cos(math.pi * min(1.0, progress)))
    return base_lr
