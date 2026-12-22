"""vLLM backend: prefix caching and FP8 for the zoo (docs/14 "free savings").

Multi-turn prompts are append-only up to the current question, so vLLM's automatic prefix caching
reuses almost the whole context between steps of an episode. Scoring is one decode step per prompt:

- each prompt is sent as ``prompt + separator`` (``ChoicePlan``; the separator is empty for single-token
  labels and ``" "`` for digit labels under Qwen / Llama 3 / OLMo), so the prefix cache still covers it;
- with ``logprobs_mode="processed_logprobs"`` (vLLM >= 0.10.2) and ``allowed_token_ids`` = the labels,
  the returned log-probabilities are already the distribution over the labels (constrained decoding);
  ``label_mass`` is then unknown (nan);
- otherwise (older vLLM) the raw top-``max_logprobs`` are read, plus the separator's own log-probability
  (one more cached request per separator token) for ``label_mass``;
- labels without a shared separator, or missing from the raw top-k, are scored exactly with
  ``prompt_logprobs`` on ``prompt + label`` (batched, but without prefix caching - a fallback only).

``icrl llm check-backend`` compares these scores with the HF backend on real prompts before any zoo run.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..tokens import common_prefix
from .base import ChoiceBackend, ChoicePlan


class VLLMBackend(ChoiceBackend):
    name = "vllm"

    def __init__(self, model_id: str, *, style: str = "chat", dtype: str = "bfloat16", quantization: str | None = None,
                 kv_cache_dtype: str | None = None, max_model_len: int = 4096, gpu_memory_utilization: float = 0.85,
                 revision: str | None = None, trust_remote_code: bool = False, seed: int = 0,
                 max_logprobs: int = 32, enforce_eager: bool = False, extra: dict | None = None) -> None:
        super().__init__()
        from vllm import LLM

        self.add_special_tokens = style == "base"
        kwargs = dict(model=model_id, dtype=dtype, enable_prefix_caching=True, max_model_len=int(max_model_len),
                      gpu_memory_utilization=float(gpu_memory_utilization), revision=revision, tokenizer_revision=revision,
                      trust_remote_code=trust_remote_code, seed=int(seed), max_logprobs=int(max_logprobs),
                      enforce_eager=enforce_eager, **(extra or {}))
        if quantization:
            kwargs["quantization"] = quantization
        if kv_cache_dtype:
            kwargs["kv_cache_dtype"] = kv_cache_dtype
        try:
            self.llm = LLM(**kwargs, logprobs_mode="processed_logprobs")
            self.processed = True
        except (TypeError, ValueError) as err:  # older vLLM: no logprobs_mode
            warnings.warn(f"vLLM without logprobs_mode ({err}); using raw top-k logprobs + exact fallback")
            self.llm = LLM(**kwargs)
            self.processed = False
        self.tokenizer = self.llm.get_tokenizer()
        self.max_logprobs = int(max_logprobs)
        self.model_id = model_id

    def _sampling(self, **kw):
        from vllm import SamplingParams

        return SamplingParams(**kw)

    def _run(self, token_lists: list[list[int]], params):
        outs = self.llm.generate([{"prompt_token_ids": t} for t in token_lists], params, use_tqdm=False)
        for o in outs:
            self.stats.prompt_tokens += len(o.prompt_token_ids)
            self.stats.cached_tokens += int(getattr(o, "num_cached_tokens", 0) or 0)
        return outs

    def _score(self, prompts, labels):
        enc = [self.encode(p) for p in prompts]
        results: list[tuple[list[float], float] | None] = [None] * len(prompts)
        groups: dict[ChoicePlan, list[int]] = {}       # one SamplingParams per label set
        no_plan: list[int] = []
        for i, (prompt, labs) in enumerate(zip(prompts, labels)):
            plan = self.choice_plan(prompt, labs)
            if plan is None:
                no_plan.append(i)
            else:
                groups.setdefault(plan, []).append(i)
        topk_miss: list[int] = []
        for plan, members in groups.items():
            ids = list(plan.label_ids)
            if self.processed:
                params = self._sampling(max_tokens=1, temperature=1.0, logprobs=len(ids), allowed_token_ids=ids,
                                        detokenize=False)
            else:
                params = self._sampling(max_tokens=1, temperature=1.0, logprobs=self.max_logprobs, detokenize=False)
            outs = self._run([enc[i] + list(plan.separator) for i in members], params)
            sep_lp = (self._separator_logprobs([enc[i] for i in members], plan.separator)
                      if plan.separator and not self.processed else np.zeros(len(members)))
            for i, o, s_lp in zip(members, outs, sep_lp):
                lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                scores = [float(lp[t].logprob) if t in lp else -np.inf for t in ids]
                if self.processed:
                    results[i] = (scores, float("nan"))
                elif all(np.isfinite(scores)):
                    # a separator outside the top k only hides label_mass; it cancels in the policy
                    sc = [float(s_lp) + x for x in scores] if np.isfinite(s_lp) else scores
                    results[i] = (sc, float(np.exp(np.logaddexp.reduce(sc))) if np.isfinite(s_lp) else float("nan"))
                else:                                   # a label is outside the raw top-k
                    topk_miss.append(i)
        exact, consistent = no_plan + topk_miss, set(topk_miss)   # topk misses: prompt + label extends the prompt
        if exact:
            vals = self._exact([enc[i] for i in exact], [[prompts[i] + lab for lab in labels[i]] for i in exact])
            for i, sc in zip(exact, vals):
                mass = float(np.exp(np.logaddexp.reduce(sc))) if i in consistent and not self.processed else float("nan")
                results[i] = (sc, mass)
        return results

    def _separator_logprobs(self, prefixes: list[list[int]], separator: tuple[int, ...]) -> np.ndarray:
        """log p(separator | prefix) from raw top-k logprobs (-inf if outside the top k); prefix-cached requests."""
        total = np.zeros(len(prefixes))
        params = self._sampling(max_tokens=1, temperature=1.0, logprobs=self.max_logprobs, detokenize=False)
        for j, t in enumerate(separator):
            outs = self._run([p + list(separator[:j]) for p in prefixes], params)
            for k, o in enumerate(outs):
                lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                total[k] += float(lp[t].logprob) if t in lp else -np.inf
        return total

    def _exact(self, prefixes: list[list[int]], full_texts: list[list[str]]) -> list[list[float]]:
        """log p(label tokens | common prefix) for every label of every prompt, in one ``prompt_logprobs`` call."""
        seqs, cuts, owner = [], [], []
        for k, (pre, texts) in enumerate(zip(prefixes, full_texts)):
            for t in texts:
                s = self.encode(t)
                seqs.append(s)
                cuts.append(max(1, common_prefix(pre, s)))
                owner.append(k)
        params = self._sampling(max_tokens=1, temperature=1.0, prompt_logprobs=0, detokenize=False)
        outs = self._run(seqs, params)
        res: list[list[float]] = [[] for _ in prefixes]
        for s, c, k, o in zip(seqs, cuts, owner, outs):
            res[k].append(float(sum(o.prompt_logprobs[p][s[p]].logprob for p in range(c, len(s)))))
        return res

    def generate(self, prompts, max_tokens, stop=None, temperature=0.6, seed=0):
        params = self._sampling(max_tokens=int(max_tokens), temperature=float(temperature), top_p=0.95,
                                stop=stop or None, seed=int(seed))
        outs = self._run([self.encode(p) for p in prompts], params)
        texts = []
        for o in outs:
            self.stats.generated_tokens += len(o.outputs[0].token_ids)
            texts.append(o.outputs[0].text)
        return texts

    def close(self) -> None:
        import gc

        try:
            from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

            del self.llm
            cleanup_dist_env_and_memory()
        except Exception:  # pragma: no cover - best effort across vLLM versions
            pass
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass
