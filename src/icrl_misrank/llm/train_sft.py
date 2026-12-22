"""Supervised fine-tuning of the controlled pool (E2): full fine-tune, label tokens supervised only.

The loss is the ordinary next-token cross-entropy on the supervised option labels (every action and the
answer for ``sft_infogain`` / ``sft_greedy``; the answer only for ``sft_answer_only``) - what a lab's SFT
does - on base-style transcripts identical to the evaluation prompts.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..utils.ledger import GpuLedger
from ..utils.platform import default_data_root
from ..utils.seeding import rng_from_keys, seed_everything
from .sft_data import build_dataset, load_dataset
from .train_common import (batches_by_length, collate, cosine_lr, label_logits, latest_checkpoint, load_trainable,
                           push_to_hub, run_dir_for, save_checkpoint, tokenize_marked, write_meta)


def train_sft(recipe_cfg: dict, seed: int, experiment: str, run_root=None, data_root=None, max_steps: int | None = None,
              tracker=None) -> Path:
    import torch

    from .backends.hf import load_tokenizer
    from .zoo import pinned_revision

    recipe = recipe_cfg["recipe"]
    tcfg = recipe_cfg["train"]
    run_dir = run_dir_for(experiment, recipe, seed, run_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists():
        print(f"[sft] {run_dir} already done")
        return run_dir
    seed_everything(seed, deterministic=False)
    envs = list(recipe_cfg["envs"])
    data_path = build_dataset(recipe, seed, envs, Path(data_root or default_data_root()),
                              n_tasks=recipe_cfg["data"].get("n_tasks_per_env"))
    rows = load_dataset(data_path)
    tok = load_tokenizer(recipe_cfg["base_model"], pinned_revision(recipe_cfg["base_model"]))
    tok.padding_side = "right"
    examples, skipped = [], 0
    for r in rows:
        ex = tokenize_marked(tok, r["text"], r["marks"])
        if ex is None:
            skipped += 1
        else:
            examples.append(ex)
    if skipped > 0.01 * len(rows):
        raise RuntimeError(f"{skipped}/{len(rows)} transcripts tokenise inconsistently with their prompts")
    meta = write_meta(run_dir, run_name=f"{recipe}__s{seed}", recipe=recipe, seed=seed, kind="sft", envs=envs,
                      base_model=recipe_cfg["base_model"], size_b=1.7, n_examples=len(examples), skipped=skipped,
                      dataset=str(data_path), config=recipe_cfg)

    epochs = float(tcfg.get("epochs", 1))
    bsz = int(tcfg["batch_episodes"])
    total = max(1, int(math.ceil(len(examples) * epochs / bsz)))
    if max_steps:
        total = min(total, int(max_steps))
    fracs = [float(f) for f in tcfg.get("checkpoints", [0.25, 0.5, 1.0])]
    save_at = {max(1, int(round(f * total))): f for f in fracs}
    start = 0
    model_src = recipe_cfg["base_model"]
    resumed = latest_checkpoint(run_dir, fracs)
    if resumed:
        f, path = resumed
        if f >= max(fracs):
            (run_dir / "DONE").write_text("ok")
            return run_dir
        start, model_src = max(s for s, ff in save_at.items() if ff == f), str(path)
        write_meta(run_dir, resumed_from=str(path), resumed_step=start)
        print(f"[sft] resuming {run_dir.name} from {path} (step {start}/{total}; optimizer restarts)")

    model = load_trainable(model_src, bool(tcfg.get("gradient_checkpointing", True)))
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.0)),
                            betas=(0.9, 0.95), fused=device.type == "cuda")
    warm = int(float(tcfg.get("warmup_frac", 0.03)) * total)
    rng = rng_from_keys("sft-batches", recipe, seed)

    def micro_batches():                            # one shuffled pass per epoch, forever
        while True:
            yield from batches_by_length(examples, int(tcfg["micro_max_tokens"]), int(tcfg["micro_max_batch"]), rng)

    stream = micro_batches()
    for _ in range(start * bsz // max(1, int(tcfg["micro_max_batch"]))):   # skip roughly the resumed data
        next(stream)
    with GpuLedger(run_dir.parents[1], job=f"llm-sft:{recipe}", run_name=meta["run_name"]):
        model.train()
        for step in range(start, total):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, float(tcfg["lr"]), warm)
            opt.zero_grad(set_to_none=True)
            n_ep, loss_sum, n_lab = 0, 0.0, 0
            while n_ep < bsz:
                batch = [examples[i] for i in next(stream)]
                ids, mask = collate(batch, tok.pad_token_id, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = label_logits(model, ids, mask, batch)
                target = torch.tensor([lab for e in batch for lab in e.labels], device=device)
                ce = torch.nn.functional.cross_entropy(logits, target, reduction="mean")
                (ce * len(batch) / bsz).backward()        # per-label mean, episodes weighted equally per step
                loss_sum += float(ce.detach()) * len(target)
                n_lab += len(target)
                n_ep += len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
            opt.step()
            if step % int(tcfg.get("log_every", 10)) == 0 or step == total - 1:
                row = {"step": step, "loss_per_label": loss_sum / max(1, n_lab), "lr": opt.param_groups[0]["lr"]}
                print(f"[sft] {meta['run_name']} step {step + 1}/{total} loss/label {row['loss_per_label']:.4f}")
                if tracker is not None:
                    tracker.log(row, step=step)
            if step + 1 in save_at:
                f = save_at[step + 1]
                path = run_dir / "checkpoints" / f"ckpt_{f:.2f}"
                save_checkpoint(model, tok, path, {"step": step + 1, "total": total, "fraction": f})
                hub = recipe_cfg.get("hub") or {}
                if hub.get("repo"):                       # off-session backup (Colab disks are ephemeral)
                    where = push_to_hub(path, hub["repo"], f"{meta['run_name']}/ckpt_{f:.2f}")
                    write_meta(run_dir, **{f"hub_ckpt_{f:.2f}": where})
    (run_dir / "DONE").write_text("ok")
    write_meta(run_dir, finished=True, steps=total)
    return run_dir


def per_label_accuracy(model, tok, examples, device, n: int = 256) -> float:  # pragma: no cover - diagnostic
    import torch

    hits, tot = 0, 0
    with torch.no_grad():
        for i in range(0, min(n, len(examples)), 8):
            batch = examples[i:i + 8]
            ids, mask = collate(batch, tok.pad_token_id, device)
            logits = label_logits(model, ids, mask, batch)
            pred = logits.argmax(-1).cpu().numpy()
            tgt = np.array([lab for e in batch for lab in e.labels])
            hits += int((pred == tgt).sum())
            tot += len(tgt)
    return hits / max(1, tot)
