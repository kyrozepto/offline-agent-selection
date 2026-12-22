"""Shared pieces of the controlled-pool trainers: tokenised transcripts, checkpoints, run directories.

Full fine-tuning keeps fp32 master weights with bf16 autocast (Qwen3-1.7B: ~27 GB of weights, gradients and
AdamW state - docs/14). Checkpoints are written in bf16 at the predeclared fractions of training
(25 / 50 / 100 %, as in the organism) with ``meta.json`` describing the run, so ``icrl llm eval
--run-dir ... --checkpoint 0.5`` can rank them. A pre-empted run restarts from its latest fractional
checkpoint (weights only; the optimizer restarts - recorded in ``meta.json: resumed_from``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.io import read_json, write_json
from ..utils.platform import default_run_root, git_commit


@dataclass
class Example:
    ids: list[int]
    positions: list[int]          # index of each supervised label token in ``ids``
    labels: list[int]             # its token id
    choice_ids: list[list[int]]   # the decision's option-label token ids (policy-restricted softmax), may be empty


def tokenize_marked(tokenizer, text: str, marks: list, option_texts: list[list[str]] | None = None) -> Example | None:
    """Token ids of a base-style transcript and the position of every supervised label.

    A label is ``separator + [label token]`` (``tokens.split_label``, the rule the scoring backends use): Qwen,
    Llama 3 and OLMo split ``" 1"`` into ``[" ", "1"]``. The separator is context common to every option (it
    cancels in the label-restricted softmax, exactly as in the backends' ``ChoicePlan`` scoring) and only the
    label token is supervised; every option must share the separator.

    Returns None when the tokenisation of a prefix is not a prefix of the full tokenisation (so the trained
    context would differ from the evaluation prompt); callers count and skip such rows.
    """
    from .tokens import encode, split_label

    ids = encode(tokenizer, text, base_style=True)
    positions, labels, choices = [], [], []
    for k, (off, lab) in enumerate(marks):
        pre = encode(tokenizer, text[:off], base_style=True)
        lab_ids = encode(tokenizer, text[:off] + lab, base_style=True)
        split = split_label(pre, lab_ids)
        if split is None or ids[:len(lab_ids)] != lab_ids:      # the transcript must continue the same way
            return None
        positions.append(len(lab_ids) - 1)
        labels.append(split[1])
        if option_texts is not None:
            opts = []
            for o in option_texts[k]:
                so = split_label(pre, encode(tokenizer, text[:off] + o, base_style=True))
                if so is None or so[0] != split[0]:                # every option shares the separator
                    return None
                opts.append(so[1])
            choices.append(opts)
    return Example(ids, positions, labels, choices)


def batches_by_length(examples: list[Example], max_tokens: int, max_batch: int, rng: np.random.Generator):
    """Shuffle, then group into micro-batches of similar length (padded tokens <= max_tokens)."""
    order = rng.permutation(len(examples))
    chunk = [order[i:i + 256] for i in range(0, len(order), 256)]
    out = []
    for c in chunk:
        c = sorted(c, key=lambda i: len(examples[i].ids))
        cur: list[int] = []
        for i in c:
            longest = max([len(examples[j].ids) for j in cur] + [len(examples[i].ids)])
            if cur and (longest * (len(cur) + 1) > max_tokens or len(cur) >= max_batch):
                out.append(cur)
                cur = []
            cur.append(int(i))
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(examples: list[Example], pad_id: int, device):
    import torch

    n = max(len(e.ids) for e in examples)
    ids = torch.full((len(examples), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(examples), n), dtype=torch.long)
    for i, e in enumerate(examples):
        ids[i, : len(e.ids)] = torch.tensor(e.ids)
        mask[i, : len(e.ids)] = 1
    return ids.to(device), mask.to(device)


def label_logits(model, ids, mask, examples: list[Example]):
    """Logits at every supervised label position (right padding, so positions are unchanged)."""
    import torch

    out = model(input_ids=ids, attention_mask=mask)
    rows, cols = [], []
    for b, e in enumerate(examples):
        rows += [b] * len(e.positions)
        cols += [p - 1 for p in e.positions]
    r = torch.tensor(rows, device=ids.device)
    c = torch.tensor(cols, device=ids.device)
    return out.logits[r, c].float()


def load_trainable(model_id: str, gradient_checkpointing: bool = True, device: str = "auto"):
    import torch
    from transformers import AutoModelForCausalLM

    from .zoo import pinned_revision

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, revision=pinned_revision(model_id))
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device)


def save_checkpoint(model, tokenizer, path: Path, info: dict) -> None:
    import torch

    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    cfg = model.config
    old = (getattr(cfg, "dtype", None), cfg.use_cache)
    cfg.dtype, cfg.use_cache = torch.bfloat16, True               # the saved weights are bf16
    try:
        model.save_pretrained(path, state_dict=state)
    finally:
        cfg.dtype, cfg.use_cache = old
    tokenizer.save_pretrained(path)
    write_json(info, path / "train_state.json")


def run_dir_for(experiment: str, recipe: str, seed: int, run_root: str | Path | None = None) -> Path:
    return Path(run_root or default_run_root()) / experiment / f"{recipe}__s{seed}"


def latest_checkpoint(run_dir: Path, fractions: list[float]) -> tuple[float, Path] | None:
    done = [(f, run_dir / "checkpoints" / f"ckpt_{f:.2f}") for f in fractions]
    done = [(f, p) for f, p in done if (p / "train_state.json").exists()]
    return max(done) if done else None


def write_meta(run_dir: Path, **info) -> dict:
    path = run_dir / "meta.json"
    meta = read_json(path) if path.exists() else {}
    meta.update(info)
    meta.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta["git_commit"] = git_commit()
    write_json(meta, path)
    return meta


def push_to_hub(path: Path, repo: str, path_in_repo: str, private: bool = True) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(path), repo_id=repo, path_in_repo=path_in_repo)
    return f"{repo}/{path_in_repo}"


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))
