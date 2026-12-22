"""Hugging Face transformers backend: exact, simple, and the reference for the vLLM backend.

Used for the controlled pool's training-time rollouts (GRPO / RFT share the model object), for the
mechanism study (hidden states, steering hooks) and as the ground truth of ``icrl llm check-backend``.
Batches are left-padded with explicit position ids, so a prompt's scores do not depend on its batch.
"""
from __future__ import annotations

import numpy as np

from ..tokens import common_prefix
from .base import ChoiceBackend

DTYPES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16",
          "float32": "float32", "fp32": "float32"}


def load_tokenizer(model_id: str, revision: str | None = None, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(model_id: str, dtype: str = "bfloat16", device: str = "auto", revision: str | None = None,
               trust_remote_code: bool = False, attn_implementation: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": getattr(torch, DTYPES.get(dtype, dtype)), "revision": revision,
              "trust_remote_code": trust_remote_code}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval()


class HFBackend(ChoiceBackend):
    name = "hf"

    def __init__(self, model_id: str | None = None, *, model=None, tokenizer=None, style: str = "chat",
                 dtype: str = "bfloat16", device: str = "auto", revision: str | None = None,
                 trust_remote_code: bool = False, max_batch_tokens: int = 65536, max_batch: int = 64,
                 attn_implementation: str | None = None) -> None:
        super().__init__()
        if model is None and model_id is None:
            raise ValueError("give model_id or model")
        self.add_special_tokens = style == "base"       # chat templates already contain BOS
        self.tokenizer = tokenizer or load_tokenizer(model_id, revision, trust_remote_code)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = model if model is not None else load_model(model_id, dtype, device, revision, trust_remote_code,
                                                                attn_implementation)
        self.max_batch_tokens, self.max_batch = int(max_batch_tokens), int(max_batch)
        self.model_id = model_id or getattr(getattr(self.model, "config", None), "_name_or_path", "in-memory")

    @property
    def device(self):
        return next(self.model.parameters()).device

    # ------------------------------------------------------------------ batching
    def _batches(self, lengths: list[int]):
        order = np.argsort(lengths, kind="stable")[::-1]
        batch: list[int] = []
        for idx in order:
            longest = lengths[batch[0]] if batch else lengths[idx]
            if batch and (len(batch) + 1) * longest > self.max_batch_tokens or len(batch) >= self.max_batch:
                yield batch
                batch = []
            batch.append(int(idx))
        if batch:
            yield batch

    def _pad(self, seqs: list[list[int]]):
        import torch

        n = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, n - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        return ids.to(self.device), mask.to(self.device), pos.to(self.device)

    def forward(self, seqs: list[list[int]], last_only: bool = True, keep: int | None = None, **kw):
        """One padded forward pass; logits are kept for the last ``keep`` positions (1 if ``last_only``, else all)."""
        import torch

        ids, mask, pos = self._pad(seqs)
        n_keep = int(keep) if keep else (1 if last_only else 0)
        with torch.no_grad():
            try:
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                 logits_to_keep=n_keep, **kw)
            except TypeError:
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, **kw)
        return out, mask

    def last_logprobs(self, seqs: list[list[int]]) -> np.ndarray:
        """[N, V] next-token log-probabilities after each sequence (float32 numpy)."""
        import torch

        res = [None] * len(seqs)
        for batch in self._batches([len(s) for s in seqs]):
            out, _ = self.forward([seqs[i] for i in batch])
            lp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1).cpu().numpy()
            for j, i in enumerate(batch):
                res[i] = lp[j]
            self.stats.prompt_tokens += sum(len(seqs[i]) for i in batch)
        return np.stack(res)

    def sequence_logprob(self, prefix: list[int], cont: list[int]) -> float:
        """log p(cont | prefix) for one sequence (diagnostics; scoring batches through ``tail_logprobs``)."""
        n = len(prefix) + len(cont)
        return float(self.tail_logprobs([prefix + cont], [[(n - p, cont[p - len(prefix)])
                                                            for p in range(len(prefix), n)]])[0].sum())

    def tail_logprobs(self, seqs: list[list[int]], queries: list[list[tuple[int, int]]]) -> list[np.ndarray]:
        """Log-probabilities of chosen tokens near the end of each sequence, in length-sorted batches.

        ``queries[i]`` is a list of ``(r, token)``: ``token`` under the next-token distribution ``r`` positions
        before the end of ``seqs[i]`` - ``r = 0`` is the token after the sequence, ``r = k`` (k >= 1) is the
        sequence's k-th last token given everything before it. Only the last ``max r + 1`` positions' logits are
        materialised (``logits_to_keep``), and the gather happens on the device.
        """
        import torch

        res: list[np.ndarray | None] = [None] * len(seqs)
        for batch in self._batches([len(s) for s in seqs]):
            k = 1 + max((r for i in batch for r, _ in queries[i]), default=0)
            out, _ = self.forward([seqs[i] for i in batch], keep=k)
            lp = torch.log_softmax(out.logits[:, -k:, :].float(), dim=-1)
            for j, i in enumerate(batch):
                rows = torch.tensor([k - 1 - r for r, _ in queries[i]], device=lp.device)
                cols = torch.tensor([t for _, t in queries[i]], device=lp.device)
                res[i] = lp[j, rows, cols].cpu().numpy().astype(float)
            self.stats.prompt_tokens += sum(len(seqs[i]) for i in batch)
        return res

    # ------------------------------------------------------------------ scoring
    def _score(self, prompts, labels):
        """One sequence per prompt on the plan's fast path; one per label (all batched) otherwise."""
        enc = [self.encode(p) for p in prompts]
        seqs, queries, owner = [], [], []
        for i, (prompt, labs) in enumerate(zip(prompts, labels)):
            plan = self.choice_plan(prompt, labs)
            if plan is not None:
                m = len(plan.separator)
                seqs.append(enc[i] + list(plan.separator))
                queries.append([(m - j, t) for j, t in enumerate(plan.separator)] + [(0, t) for t in plan.label_ids])
                owner.append((i, -1))
                continue
            for li, lab in enumerate(labs):                  # exact fallback: log p(label tokens | common prefix)
                full = self.encode(prompt + lab)
                c = max(1, common_prefix(enc[i], full))
                seqs.append(full)
                queries.append([(len(full) - p, full[p]) for p in range(c, len(full))])
                owner.append((i, li))
        vals = self.tail_logprobs(seqs, queries) if seqs else []
        scores: list[list[float]] = [[-np.inf] * len(labs) for labs in labels]
        mass = [float("nan")] * len(prompts)
        for (i, li), v in zip(owner, vals):
            if li < 0:
                m = len(v) - len(labels[i])
                sc = float(v[:m].sum()) + v[m:]                # shared separator term + label token
                scores[i] = [float(x) for x in sc]
                mass[i] = float(np.exp(np.logaddexp.reduce(sc)))
            else:
                scores[i][li] = float(v.sum())
        return list(zip(scores, mass))

    def generate(self, prompts, max_tokens, stop=None, temperature=0.6, seed=0):
        import torch

        torch.manual_seed(seed)
        texts = []
        for batch in self._batches([len(self.encode(p)) for p in prompts]):
            seqs = [self.encode(prompts[i]) for i in batch]
            ids, mask, _ = self._pad(seqs)
            with torch.no_grad():
                gen = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=int(max_tokens),
                                          do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                          stop_strings=stop or None, tokenizer=self.tokenizer,
                                          pad_token_id=self.tokenizer.pad_token_id)
            new = gen[:, ids.shape[1]:]
            for j, i in enumerate(batch):
                t = self.tokenizer.decode(new[j], skip_special_tokens=True)
                for s in stop or []:
                    t = t.split(s)[0]
                texts.append((i, t))
                self.stats.generated_tokens += int((new[j] != self.tokenizer.pad_token_id).sum())
        return [t for _, t in sorted(texts)]

    def close(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
