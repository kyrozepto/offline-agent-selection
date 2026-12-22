"""Quick offline-vs-online probes during training (for W&B dashboards only).

At every selection checkpoint (and every ``monitor_every`` steps if set) the
runner logs, on a small fixed slice of the selection split:

    monitor/offline_terminal_loss   Protocol B at full length (supplied evidence)
    monitor/online_terminal_loss    Protocol A (self-collected evidence)
    monitor/online_regret           normalised cumulative regret / trial regret

These curves let you *watch* offline and online rankings diverge during
training. They never drive training or selection: the predeclared selection
procedure runs afterwards on the full validation split.
"""
from __future__ import annotations

import numpy as np

from ..tasks.manifests import load_tasks
from .factory import agent_from_model, is_bandit
from .protocols import offline_terminal_key, protocol_a, protocol_b


def make_monitor(cfg: dict, device, n_tasks: int | None = None):
    if cfg["method"]["kind"] == "gaussian_prior":
        return None
    n = int(n_tasks or cfg["method"]["train"].get("monitor_tasks", 200))
    tasks = load_tasks(cfg["family"], cfg["family"]["protocols"]["selection"]["split"], limit=n)
    key = offline_terminal_key(cfg)
    kind = cfg["method"]["kind"]
    regret_key = "cum_regret_norm" if is_bandit(cfg) else "norm_regret"

    def monitor(model, step: int) -> dict:
        agent = agent_from_model(cfg, model, kind, device)
        off = protocol_b(cfg, tasks, agent)[key]
        on, _ = protocol_a(cfg, tasks, agent, stream="monitor")
        out = {"monitor/offline_terminal_loss": float(np.mean(off)),
               "monitor/online_terminal_loss": float(np.mean(on["terminal_loss"])),
               "monitor/online_regret": float(np.mean(on[regret_key]))}
        rare = tasks.regime == 1
        if rare.any():
            out["monitor/online_terminal_loss_rare"] = float(np.mean(on["terminal_loss"][rare]))
            out["monitor/offline_terminal_loss_rare"] = float(np.mean(off[rare]))
        return out

    return monitor
