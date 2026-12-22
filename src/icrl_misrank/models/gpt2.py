"""A minimal GPT-2 backbone, numerically equivalent to ``transformers.GPT2Model``.

The public DPT and CV-ICRL code feed ``inputs_embeds`` into Hugging Face's
``GPT2Model``. We re-implement the same computation (pre-LayerNorm blocks,
learned absolute position embeddings, tanh-GELU MLP, GPT-2 initialisation
including the 1/sqrt(2 n_layer) residual scaling) so that:

- the model does not break when ``transformers`` changes its API, and
- attention uses PyTorch's fused ``scaled_dot_product_attention``.

``tests/test_gpt2_equivalence.py`` copies weights between this module and
``transformers.GPT2Model`` and checks that outputs match.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    n_positions: int
    n_embd: int = 128
    n_layer: int = 4
    n_head: int = 4
    dropout: float = 0.0          # used for resid, embedding and attention dropout (as in DPT)
    layer_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPT2Config) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPT2Config) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT2Backbone(nn.Module):
    """``inputs_embeds -> last_hidden_state`` exactly like ``GPT2Model``."""

    def __init__(self, cfg: GPT2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=cfg.initializer_range / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        T = inputs_embeds.shape[1]
        if T > self.cfg.n_positions:
            raise ValueError(f"Sequence length {T} exceeds n_positions={self.cfg.n_positions}")
        pos = torch.arange(T, device=inputs_embeds.device)
        x = self.drop(inputs_embeds + self.wpe(pos)[None])
        for block in self.h:
            x = block(x)
        return self.ln_f(x)

    @torch.no_grad()
    def load_hf_state_dict(self, hf_state: dict) -> None:
        """Load weights from a ``transformers.GPT2Model`` state dict (Conv1D weights transposed)."""
        own = self.state_dict()
        for key in own:
            src = hf_state[key]
            if key.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                src = src.t()
            own[key].copy_(src)

    def hf_state_dict(self) -> dict:
        """Export weights in ``transformers.GPT2Model`` layout (for cross-checks)."""
        out = {}
        for key, value in self.state_dict().items():
            if key.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                value = value.t().contiguous()
            out[key] = value
        return out
