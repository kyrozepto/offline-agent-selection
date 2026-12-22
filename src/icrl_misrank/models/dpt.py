"""Decision-Pretrained Transformer (Lee et al., NeurIPS 2023).

Follows ``net.Transformer`` in the public repository (commit 15172df):

- one token per context transition: ``[s, onehot(a), s', r]`` -> linear embedding;
- a *query* token ``[s_query, 0, 0, 0]`` placed **first**;
- a causal GPT-2 backbone; a linear head predicts action logits at every
  position. Position ``j`` has seen the query and the first ``j`` transitions,
  so one forward pass trains on all context prefixes at once;
- at deployment the logits at the last position are used and the action is
  sampled from their softmax (native action sampling).

Documented differences from the public code (see docs/03_methods.md):

- the public code builds ``GPT2Config(n_head=1)`` regardless of ``--head``;
  we pass ``n_head`` through (set ``n_head: 1`` to reproduce it exactly);
- ``n_positions`` is ``1 + max_context`` instead of ``4 * (1 + horizon)``
  (the extra rows are never used);
- optional supervision of position 0 (empty context), see ``DPTTrainer``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .gpt2 import GPT2Backbone, GPT2Config


class DPT(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, max_context: int, n_embd: int = 128,
                 n_layer: int = 4, n_head: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_context = max_context
        self.backbone = GPT2Backbone(GPT2Config(
            n_positions=1 + max_context, n_embd=n_embd, n_layer=n_layer, n_head=n_head, dropout=dropout))
        self.embed_transition = nn.Linear(2 * state_dim + action_dim + 1, n_embd)
        self.pred_actions = nn.Linear(n_embd, action_dim)

    def forward(self, query_states: torch.Tensor, ctx_states: torch.Tensor, ctx_actions: torch.Tensor,
                ctx_next_states: torch.Tensor, ctx_rewards: torch.Tensor) -> torch.Tensor:
        """Return action logits ``[B, L + 1, A]`` (position 0 = empty context).

        query_states [B, S]; ctx_states/ctx_next_states [B, L, S];
        ctx_actions [B, L, A] one-hot; ctx_rewards [B, L].
        """
        B = query_states.shape[0]
        pad = query_states.new_zeros(B, 1, self.action_dim + self.state_dim + 1)
        query = torch.cat([query_states[:, None, :], pad], dim=2)
        ctx = torch.cat([ctx_states, ctx_actions, ctx_next_states, ctx_rewards[..., None]], dim=2)
        seq = torch.cat([query, ctx.to(query.dtype)], dim=1)
        return self.pred_actions(self.backbone(self.embed_transition(seq)))

    def last_logits(self, *args: torch.Tensor) -> torch.Tensor:
        return self.forward(*args)[:, -1, :]
