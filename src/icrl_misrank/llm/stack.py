"""Week-1 stack checks for the Blackwell (sm_120) runtime and the scoring backends (docs/14 risk 2).

``icrl llm check-stack``    torch / CUDA / sm_120 kernels, bf16 + FP8 capability, vLLM / transformers versions,
                            HF token, free disk - before any GPU hour is spent.
``icrl llm check-backend``  per candidate: label tokenisation, label mass (format adherence; the zoo
                            exclusion rule of protocol/llm/protocol.yaml) and the agreement of the vLLM scores
                            with the HF reference on the same prompts.
"""
from __future__ import annotations

import os
import shutil
from importlib import metadata
from pathlib import Path

import numpy as np

from ..utils.platform import default_run_root, get_secret, gpu_info


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def check_stack() -> dict:
    info = gpu_info()
    rep: dict = {"torch": info.get("torch"), "torch_cuda": info.get("torch_cuda"), "cuda": info.get("cuda_available"),
                 "gpu": (info.get("gpu_names") or ["none"])[0], "capability": (info.get("gpu_capability") or ["-"])[0],
                 "arch_list": info.get("arch_list"), "bf16": info.get("bf16_supported"),
                 "vllm": _version("vllm"), "transformers": _version("transformers"), "flash_attn": _version("flash-attn"),
                 "huggingface_hub": _version("huggingface-hub"),
                 "hf_token": bool(get_secret("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
                 "disk_free_gb": round(shutil.disk_usage(os.getcwd()).free / 2**30, 1)}
    cap = rep["capability"]
    major = int(cap.split(".")[0]) if cap and cap[0].isdigit() else 0
    problems = []
    if not rep["cuda"]:
        problems.append("no CUDA device")
    if major >= 12 and not any(a.startswith("sm_12") for a in (rep["arch_list"] or [])):
        problems.append("torch has no sm_120 kernels: install a CUDA >= 12.8 build (docs/15 section 5)")
    rep["fp8_capable"] = major > 8 or cap in ("8.9",)
    if rep["vllm"] is None:
        problems.append("vllm not installed (zoo runs need it; HF-only runs still work)")
    tv = rep["transformers"] or "0"
    if tuple(int(x) for x in tv.split(".")[:2] if x.isdigit()) < (4, 57):
        problems.append("transformers < 4.57 cannot load Olmo 3 (zoo stage checkpoints)")
    if not rep["hf_token"]:
        problems.append("no HF_TOKEN: gated models (Llama, Gemma) will fail")
    if rep["cuda"]:
        try:
            import torch

            x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
            (x @ x).sum().item()
            rep["bf16_matmul"] = "ok"
        except Exception as err:  # noqa: BLE001
            problems.append(f"bf16 matmul failed: {err}")
    rep["problems"] = problems
    rep["ok"] = not any(p.startswith(("no CUDA", "torch has no")) for p in problems)
    return rep


def check_prompts(cfg: dict, renderer, n: int = 32, seed: int = 0):
    """Prompts and label sets of ``n`` validation tasks at random points of a uniform-logger history."""
    from ..tasks.manifests import load_tasks
    from . import rollout as R
    from .render import Episode, option_labels

    tasks = load_tasks(cfg["family"], "valid", limit=n)
    acts = R.logger_actions(tasks, tasks.budget, stream="check/logger")
    runner = R.Runner(tasks)
    st = runner.new_state()
    for t in range(tasks.budget):
        runner.execute(st, acts[:, t], True)
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    for i in range(len(tasks)):
        L = int(rng.integers(tasks.budget + 1))
        ep = Episode(st.eps[i].steps[:L])
        a_lab, y_lab = option_labels(tasks, i)
        for kind, labs in (("action", a_lab), ("answer", y_lab)):
            if kind == "action" and L >= tasks.budget:
                continue
            prompts.append(renderer.render(tasks, i, ep, kind))
            labels.append([renderer.label_text(x) for x in labs])
    return prompts, labels


def label_tokenisation(backend) -> dict:
    """How the labels seen so far tokenise after their prompts (``ChoiceBackend.label_split`` cache)."""
    splits = list(backend._label_cache.values())
    return {"single_token_labels": all(v is not None and not v[0] for v in splits),
            "separator_labels": sum(v is not None and bool(v[0]) for v in splits),   # e.g. " 1" -> " ", "1"
            "unsplittable_labels": sum(v is None for v in splits)}                    # exact sequence scoring


def check_backend(spec: dict, envs: list[str], n: int = 32, compare_vllm: bool = True) -> dict:
    from .config import compose_llm
    from .zoo import build_backend
    from .render import Renderer

    report: dict = {"candidate": spec["name"], "model": spec["model"], "envs": {}}
    if not spec.get("check_hf", True):          # e.g. pre-quantised FP8 checkpoints HF cannot load
        report["note"] = "HF reference skipped (check_hf: false); label mass not measured"
        report["excluded_by_format_rule"] = False
        return report
    hf = build_backend(spec, "hf")
    sets = {}
    for env in envs:
        cfg = compose_llm(env)
        r = Renderer(spec.get("style", "chat"), hf.tokenizer, spec.get("system", "separate"))
        prompts, labels = check_prompts(cfg, r, n)
        res = hf.choice_logprobs(prompts, labels)
        sets[env] = (prompts, labels, res.logprobs)
        report["envs"][env] = {"n_prompts": len(prompts), "label_mass_median": float(np.nanmedian(res.label_mass)),
                               "label_mass_min": float(np.nanmin(res.label_mass)),
                               **label_tokenisation(hf)}
    hf.close()
    if compare_vllm and spec.get("backend", "vllm") == "vllm":
        try:
            vb = build_backend(spec, "vllm")
            for env, (prompts, labels, lp_hf) in sets.items():
                lp_v = vb.choice_logprobs(prompts, labels).logprobs
                p_v, p_hf = np.exp(lp_v), np.exp(lp_hf)
                per_prompt = np.nanmax(np.abs(p_v - p_hf), axis=1)            # worst label of each prompt
                tv = 0.5 * np.nansum(np.abs(p_v - p_hf), axis=1)              # total variation per prompt
                valid = np.isfinite(lp_hf).any(axis=1)
                argmax_agree = np.nanargmax(np.where(np.isfinite(lp_v), lp_v, -np.inf), axis=1) == \
                    np.nanargmax(np.where(np.isfinite(lp_hf), lp_hf, -np.inf), axis=1)
                # the max alone cannot tell a few near-tie prompts from a systematic offset (pilot 2026-10-13)
                report["envs"][env].update({
                    "max_abs_prob_diff_vllm_vs_hf": float(np.nanmax(per_prompt)),
                    "median_abs_prob_diff_vllm_vs_hf": float(np.nanmedian(per_prompt)),
                    "p95_abs_prob_diff_vllm_vs_hf": float(np.nanpercentile(per_prompt, 95)),
                    "frac_prompts_diff_gt_0.05": float(np.mean(per_prompt[valid] > 0.05)),
                    "mean_tv_vllm_vs_hf": float(np.nanmean(tv)),
                    "argmax_agreement": float(np.mean(argmax_agree[valid])),
                })
            report["vllm_processed_logprobs"] = bool(getattr(vb, "processed", False))
            vb.close()
        except Exception as err:  # noqa: BLE001 - reported, not fatal
            report["vllm_error"] = f"{type(err).__name__}: {err}"[:300]
    masses = [e["label_mass_median"] for e in report["envs"].values()]
    report["excluded_by_format_rule"] = bool(masses and min(masses) < 0.5)
    return report


def format_report_path(run_root: str | Path | None, candidate: str) -> Path:
    return Path(run_root or default_run_root()) / "llm_checks" / f"{candidate}.json"
