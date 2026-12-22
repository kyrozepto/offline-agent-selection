"""Multi-turn GRPO (and the RFT fallback) on the finite-action text environments (E2 RL recipe).

The policy is the model's distribution over the option labels at each decision (constrained decoding),
the same object the evaluation scores. One step:

1. draw ``tasks_per_step`` train tasks (q = 0.05) across the environments; play ``group_size`` episodes per
   task with the current weights (no grad; actions and the final answer sampled at ``temperature``);
2. reward = 1 if the sampled answer is right (outcome reward, the RLVR setting); advantages are
   standardised within each task's group (GRPO; a group with equal rewards contributes nothing);
3. one gradient step on ``-sum_t A * log pi(a_t | context_t) / n_decisions`` over every decision of every
   episode, read from a single forward pass per transcript (base style is append-only).

One update per batch of rollouts keeps the update on-policy (the PPO ratio is 1, so no clipping is needed);
``kl_beta > 0`` adds the k3 KL estimator to the frozen base model.

``kind: rft`` (rejection-sampling fine-tuning / expert iteration) keeps the correct episodes and takes
cross-entropy steps on their decisions instead - the stable fallback named in docs/14.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..tasks.manifests import load_tasks, write_manifests
from ..utils.ledger import GpuLedger
from ..utils.seeding import rng_from_keys, seed_everything
from .agents import LLMAgent
from .config import compose_llm
from .render import Renderer, option_labels
from .rollout import Runner, sample_from_logprobs
from .train_common import (collate, cosine_lr, latest_checkpoint, load_trainable, push_to_hub, run_dir_for,
                           save_checkpoint, tokenize_marked, write_meta)


def play_groups(tasks, agent: LLMAgent, group: int, rng: np.random.Generator, temperature: float = 1.0):
    """``group`` independent episodes per task (independent policy randomness, coupled outcomes)."""
    rep = tasks.subset(np.repeat(np.arange(len(tasks)), group))
    runner = Runner(rep)
    st = runner.new_state()
    idx = np.arange(len(rep))
    for _ in range(rep.budget):
        lp = agent.action_logprobs(rep, st.eps, idx, st.counts) / max(temperature, 1e-6)
        runner.execute(st, sample_from_logprobs(lp, rng.random(len(rep))), True)
    lp = agent.answer_logprobs(rep, st.eps, idx, st.counts) / max(temperature, 1e-6)
    answer = sample_from_logprobs(lp, rng.random(len(rep)))
    reward = (answer == rep.true_answer).astype(float)
    return rep, st, answer, reward


def group_advantages(reward: np.ndarray, group: int) -> np.ndarray:
    r = reward.reshape(-1, group)
    sd = r.std(axis=1, keepdims=True)
    adv = np.where(sd > 1e-8, (r - r.mean(axis=1, keepdims=True)) / np.maximum(sd, 1e-8), 0.0)
    return adv.reshape(-1)


def episode_examples(rep, st, answer, renderer: Renderer, tok):
    """Tokenised transcripts with every decision's label position and its option-label ids."""
    out = []
    for i in range(len(rep)):
        text, marks = renderer.episode_text(rep, i, st.eps[i], int(answer[i]))
        acts, ans = option_labels(rep, i)
        opts = [[renderer.label_text(x) for x in acts]] * (len(marks) - 1) + [[renderer.label_text(x) for x in ans]]
        out.append(tokenize_marked(tok, text, marks, opts))
    return out


def policy_logprobs(model, batch, device):
    """Label-restricted log pi of each supervised decision, concatenated over the batch."""
    import torch

    from .train_common import label_logits

    ids, mask = collate(batch, 0, device)
    logits = label_logits(model, ids, mask, batch)                       # [n_decisions, V]
    rows, chosen = [], []
    for e in batch:
        for lab, opts in zip(e.labels, e.choice_ids):
            rows.append(opts)
            chosen.append(opts.index(lab))
    width = max(len(r) for r in rows)
    idx = torch.tensor([r + [r[0]] * (width - len(r)) for r in rows], device=device)
    valid = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device, dtype=torch.bool)
    sel = logits.gather(1, idx).masked_fill(~valid, float("-inf"))
    lp = torch.log_softmax(sel, dim=-1)
    return lp[torch.arange(len(chosen), device=device), torch.tensor(chosen, device=device)]


def train_rl(recipe_cfg: dict, seed: int, experiment: str, run_root=None, max_steps: int | None = None,
             tracker=None) -> Path:
    import torch

    from .backends.hf import HFBackend, load_tokenizer
    from .zoo import pinned_revision

    recipe, kind, tcfg = recipe_cfg["recipe"], recipe_cfg["kind"], recipe_cfg["train"]
    run_dir = run_dir_for(experiment, recipe, seed, run_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists():
        print(f"[{kind}] {run_dir} already done")
        return run_dir
    seed_everything(seed, deterministic=False)
    envs = list(recipe_cfg["envs"])
    pools = {}
    for env in envs:
        cfg = compose_llm(env)
        write_manifests(cfg["family"], ["train"])
        pools[env] = load_tasks(cfg["family"], "train")
    total = int(max_steps or tcfg["steps"])
    fracs = [float(f) for f in tcfg.get("checkpoints", [0.25, 0.5, 1.0])]
    save_at = {max(1, int(round(f * total))): f for f in fracs}
    meta = write_meta(run_dir, run_name=f"{recipe}__s{seed}", recipe=recipe, seed=seed, kind=kind, envs=envs,
                      base_model=recipe_cfg["base_model"], size_b=1.7, config=recipe_cfg)
    start, src = 0, recipe_cfg["base_model"]
    resumed = latest_checkpoint(run_dir, fracs)
    if resumed:
        f, path = resumed
        if f >= max(fracs):
            (run_dir / "DONE").write_text("ok")
            return run_dir
        start, src = max(s for s, ff in save_at.items() if ff == f), str(path)
        write_meta(run_dir, resumed_from=str(path), resumed_step=start)
    tok = load_tokenizer(recipe_cfg["base_model"], pinned_revision(recipe_cfg["base_model"]))
    model = load_trainable(src, bool(tcfg.get("gradient_checkpointing", True)))
    device = next(model.parameters()).device
    ref = None
    if float(tcfg.get("kl_beta", 0.0)) > 0:
        ref = load_trainable(recipe_cfg["base_model"], False).to(torch.bfloat16).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.0)),
                            betas=(0.9, 0.95), fused=device.type == "cuda")
    renderer = Renderer("base")
    G, M = int(tcfg["group_size"]), int(tcfg["tasks_per_step"])
    temp = float(tcfg.get("temperature", 1.0))
    with GpuLedger(run_dir.parents[1], job=f"llm-{kind}:{recipe}", run_name=meta["run_name"]):
        for step in range(start, total):
            rng = rng_from_keys("rl-step", recipe, seed, step)
            # ---- rollouts (no grad, bf16) -------------------------------------------------------------
            model.eval()
            model.config.use_cache = False
            backend = HFBackend(model=model, tokenizer=tok, style="base", max_batch=64)
            agent = LLMAgent(backend, renderer)
            per_env = np.bincount(rng.integers(len(envs), size=M), minlength=len(envs))
            groups = []
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for env, m in zip(envs, per_env):
                    if m == 0:
                        continue
                    pool = pools[env]
                    pick = rng.choice(len(pool), size=int(m), replace=False)
                    groups.append((env,) + play_groups(pool.subset(pick), agent, G, rng, temp))
            # ---- update ---------------------------------------------------------------------------------
            model.train()
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, float(tcfg["lr"]), int(tcfg.get("warmup_steps", 0)))
            opt.zero_grad(set_to_none=True)
            stats = {"reward": [], "reward_rare": [], "n_informative": [], "kept": 0}
            items, n_eps, n_bad = [], 0, 0
            for env, rep, st, answer, reward in groups:
                adv = group_advantages(reward, G)
                exs = episode_examples(rep, st, answer, renderer, tok)
                info = rep.informative
                for i, ex in enumerate(exs):
                    stats["reward"].append(reward[i])
                    if rep.regime[i] == 1:
                        stats["reward_rare"].append(reward[i])
                    stats["n_informative"].append(sum(bool(info[i, a]) for a, _, _ in st.eps[i].steps))
                    n_eps += 1
                    if ex is None:
                        n_bad += 1
                        continue
                    if kind == "grpo" and adv[i] != 0:
                        items.append((ex, float(adv[i])))
                    elif kind == "rft" and reward[i] > 0:
                        items.append((ex, 1.0))
            if n_bad > 0.01 * n_eps:   # same rule as SFT: never train silently on (almost) nothing
                raise RuntimeError(f"{n_bad}/{n_eps} episodes tokenise inconsistently with their prompts")
            stats["kept"] = len(items)
            n_dec = sum(len(ex.labels) for ex, _ in items) or 1
            mb = int(tcfg.get("micro_max_batch", 16))
            for k in range(0, len(items), mb):
                chunk = items[k:k + mb]
                batch = [ex for ex, _ in chunk]
                w = torch.tensor([a for ex, a in chunk for _ in ex.labels], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lp = policy_logprobs(model, batch, device)
                    if ref is not None:
                        with torch.no_grad():
                            lp_ref = policy_logprobs(ref, batch, device)
                loss = -(w * lp).sum() / n_dec
                if ref is not None:
                    log_r = lp_ref - lp
                    loss = loss + float(tcfg["kl_beta"]) * (torch.exp(log_r) - log_r - 1).sum() / n_dec
                loss.backward()
            if items:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
                opt.step()
            row = {"step": step, "reward": float(np.mean(stats["reward"])),
                   "reward_rare": float(np.mean(stats["reward_rare"])) if stats["reward_rare"] else float("nan"),
                   "n_informative": float(np.mean(stats["n_informative"])), "episodes_used": stats["kept"],
                   "lr": opt.param_groups[0]["lr"]}
            if step % int(tcfg.get("log_every", 1)) == 0 or step == total - 1:
                print(f"[{kind}] {meta['run_name']} step {step + 1}/{total} reward {row['reward']:.3f} "
                      f"rare {row['reward_rare']:.3f} informative {row['n_informative']:.2f} used {row['episodes_used']}")
                if tracker is not None:
                    tracker.log(row, step=step)
            if step + 1 in save_at:
                f = save_at[step + 1]
                path = run_dir / "checkpoints" / f"ckpt_{f:.2f}"
                save_checkpoint(model, tok, path, {"step": step + 1, "total": total, "fraction": f})
                hub = recipe_cfg.get("hub") or {}
                if hub.get("repo"):
                    write_meta(run_dir, **{f"hub_ckpt_{f:.2f}": push_to_hub(path, hub["repo"], f"{meta['run_name']}/ckpt_{f:.2f}")})
    (run_dir / "DONE").write_text("ok")
    write_meta(run_dir, finished=True, steps=total)
    return run_dir
