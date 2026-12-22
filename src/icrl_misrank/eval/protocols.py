"""The paired evaluation protocols (outline, Section 8) for both task families.

Protocol A  ordinary online adaptation: empty history, the frozen agent chooses
            every action for the whole budget.
Protocol B  supplied evidence: an agent-independent public logger creates the
            history; we measure the decision the agent would take next.
            Logger rewards are never credited to the agent.
Protocol C  matched intervention from the same history: fork at a fixed point;
            branches differ only in a short block, then the same frozen agent
            continues with the same remaining budget. Diagnostic branches:

            control         native block, retained
            explore_retain  balanced exploration / systematic search, retained   (treatment)
            explore_drop    same forced block executed, observations NOT retained
            control_mask    native block NOT retained (matched masking control)
            redundant       equal-length block with no regime information, retained

Dose        supplied histories with a fixed amount of corrective evidence.

All functions return per-task outcome arrays (dicts) so callers can build
tables with task identifiers.
"""
from __future__ import annotations

import numpy as np

from ..data.bandit_loggers import balanced_dose_history, uniform_logger
from ..envs.bandit import BanditTasks
from . import bandit_rollout as br
from . import darkroom_rollout as dr

BRANCHES = ("control", "explore_retain", "explore_drop", "control_mask", "redundant")


# --------------------------------------------------------------------------- bandit

def bandit_protocol_a(tasks: BanditTasks, agent, pcfg: dict, stream: str = "A",
                      budget: int | None = None) -> tuple[dict, np.ndarray]:
    T = int(budget or pcfg["budget"])
    runner = br.BanditRunner(tasks, agent, T, table_len=max(T, 2 * int(pcfg["budget"])))
    state = runner.run(runner.new_state(), T, f"{stream}/native")
    metrics = br.trial_metrics(runner, state, pcfg.get("recovery"))
    curve = np.concatenate([state.probe[:, :T], metrics["terminal_loss"][:, None]], axis=1)
    metrics["loss_after_16"] = curve[:, min(16, T)]
    return metrics, curve


def bandit_decision_loss_on(tasks: BanditTasks, agent, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    agent.reset(tasks)
    probs = agent.probs(actions, rewards)
    return (probs * tasks.gaps).sum(axis=1) / tasks.norm_gap


def bandit_protocol_b(tasks: BanditTasks, agent, pcfg: dict) -> dict:
    lengths = [int(L) for L in pcfg["offline_lengths"]]
    log = uniform_logger(tasks, max(lengths))
    return {f"offline_loss_L{L}": bandit_decision_loss_on(tasks, agent, log["actions"][:, :L], log["rewards"][:, :L])
            for L in lengths}


def bandit_protocol_c(tasks: BanditTasks, agent, pcfg: dict, stream: str = "C") -> dict[str, dict]:
    T = int(pcfg["budget"])
    icfg = pcfg["intervention"]
    fork, block = int(icfg["fork_step"]), int(icfg["block_len"])
    runner = br.BanditRunner(tasks, agent, T, table_len=2 * T)
    prefix = runner.run(runner.new_state(), fork, f"{stream}/prefix")
    explore = br.balanced_block(tasks, block, f"{stream}/explore_order")
    redundant = br.redundant_block(tasks, block)
    plans = {
        "control": (None, True),
        "explore_retain": (explore, True),
        "explore_drop": (explore, False),
        "control_mask": (None, False),
        "redundant": (redundant, True),
    }
    out = {}
    for name in icfg.get("branches", BRANCHES):
        forced, retain = plans[name]
        st = prefix.copy()
        runner.run(st, block, f"{stream}/{name}/block", forced=forced, retain=retain)
        after_block = runner.decision_loss(st)
        runner.run(st, T - fork - block, f"{stream}/{name}/rest")
        m = br.trial_metrics(runner, st, pcfg.get("recovery"))
        m["loss_after_block"] = after_block
        m["regret_after_block"] = st.regret[:, fork + block:T].sum(axis=1)
        out[name] = m
    return out


def bandit_dose(tasks: BanditTasks, agent, pcfg: dict) -> dict:
    dcfg = pcfg["dose"]
    out = {}
    for dose in dcfg["doses"]:
        h = balanced_dose_history(tasks, int(dose), dcfg.get("composition", "balanced"))
        out[f"dose_loss_{int(dose)}"] = bandit_decision_loss_on(tasks, agent, h["actions"], h["rewards"])
    return out


def bandit_own_action_probe(tasks: BanditTasks, agent, q_prior: float, delta: float, sigma: float,
                            safe_shift: float = 0.0, ks=(0, 1, 4, 16, 64)) -> dict:
    """Does the agent read its *own* uninformative actions as evidence? (exploratory mechanism probe)

    For each k, supply histories of k safe-arm pulls (rewards from the coupled table), with and
    without one candidate pull appended, and record the agent's probability of the candidate
    next to the exact posterior P(candidate is best) under the training prior ``q_prior``.
    Safe pulls carry no regime information (unless ``safe_shift`` > 0), so a calibrated
    learner stays at the prior however many safe pulls it sees. A model whose probability
    falls with k treats the safe pulls - which its own policy mostly produces - as evidence
    ("self-delusion"), which suppresses exploration and the effect of corrective evidence.
    """
    from ..agents.bandit_agents import ExactPosteriorAgent

    cand, safe = tasks.arm_with_role(1), tasks.arm_with_role(0)
    if (cand < 0).any() or (safe < 0).any():
        raise ValueError("The own-action probe needs tasks with a safe and a candidate arm")
    rows = np.arange(len(tasks))
    kmax = max(ks)
    table = tasks.reward_table(max(kmax, 1) + 1)
    exact = ExactPosteriorAgent(q_prior, delta, sigma, safe_shift)
    agent.reset(tasks)
    exact.reset(tasks)
    out = {}
    for k in ks:
        acts = np.repeat(safe[:, None], k, axis=1)
        rews = table[rows[:, None], acts, np.arange(k)[None, :]] if k else np.zeros((len(tasks), 0))
        out[f"p_cand_safe{k}"] = agent.probs(acts, rews)[rows, cand]
        out[f"bayes_safe{k}"] = exact.posterior_rare(acts, rews)
        acts1 = np.concatenate([acts, cand[:, None]], axis=1)
        rews1 = np.concatenate([rews, table[rows, cand, 0][:, None]], axis=1)
        out[f"p_cand_safe{k}_cand1"] = agent.probs(acts1, rews1)[rows, cand]
        out[f"bayes_safe{k}_cand1"] = exact.posterior_rare(acts1, rews1)
    return out


# --------------------------------------------------------------------------- dark room

def _dr_runner(tasks, agent, pcfg) -> dr.DarkroomRunner:
    return dr.DarkroomRunner(tasks, agent, int(pcfg["episodes"]), stop_at_goal=bool(pcfg.get("search_stop_at_goal", True)))


def darkroom_protocol_a(tasks, agent, pcfg: dict, stream: str = "A", episode_probes: bool = False,
                        probe_at: list[int] | None = None) -> tuple[dict, np.ndarray | None]:
    """``probe_at`` limits the episode probes to these episode counts (others stay nan; no recovery times)."""
    E = int(pcfg["episodes"])
    n_mc = int(pcfg.get("continuation_samples", 8))
    runner = _dr_runner(tasks, agent, pcfg)
    state = runner.new_state()
    probes = np.full((len(tasks), E + 1), np.nan) if episode_probes else None
    wanted = None if probe_at is None else {int(e) for e in probe_at}
    for e in range(E):
        if episode_probes and (wanted is None or e in wanted):
            probes[:, e] = runner.normalised_deficit(runner.continuation_value(state, f"{stream}/probe{e}", n_mc))
        runner.run_episode(state, "native", True, f"{stream}/native")
    terminal = runner.continuation_value(state, f"{stream}/terminal", n_mc)
    metrics = dr.trial_metrics(runner, state, terminal, E)
    if episode_probes:
        probes[:, E] = metrics["terminal_loss"]
        rc = pcfg.get("recovery")
        if rc and wanted is None:
            rt = br.recovery_times(probes, float(rc["threshold"]), int(rc["consecutive"]))
            metrics["recovery_episodes"] = rt
            metrics["recovered"] = (~np.isnan(rt)).astype(float)
    return metrics, probes


def darkroom_protocol_b(tasks, agent, pcfg: dict) -> dict:
    n_mc = int(pcfg.get("continuation_samples", 8))
    runner = _dr_runner(tasks, agent, pcfg)
    lengths = sorted(int(k) for k in pcfg["offline_episodes"])
    state = runner.new_state()
    out = {}
    logger_mode = {"search": "search", "oracle": "oracle"}[pcfg.get("offline_logger", "search")]
    for e in range(max(lengths)):
        runner.run_episode(state, logger_mode, True, "B/logger")
        if e + 1 in lengths:
            value = runner.continuation_value(state, f"B/cont{e + 1}", n_mc)
            out[f"offline_loss_E{e + 1}"] = runner.normalised_deficit(value)
    return out


def darkroom_protocol_c(tasks, agent, pcfg: dict, stream: str = "C") -> dict[str, dict]:
    E = int(pcfg["episodes"])
    icfg = pcfg["intervention"]
    fork, block = int(icfg["fork_episode"]), int(icfg.get("block_episodes", 1))
    n_mc = int(pcfg.get("continuation_samples", 8))
    runner = _dr_runner(tasks, agent, pcfg)
    prefix = runner.new_state()
    for _ in range(fork):
        runner.run_episode(prefix, "native", True, f"{stream}/prefix")
    plans = {
        "control": ("native", True),
        "explore_retain": ("search", True),
        "explore_drop": ("search", False),
        "control_mask": ("native", False),
        "redundant": ("stay", True),
    }
    out = {}
    for name in icfg.get("branches", BRANCHES):
        mode, retain = plans[name]
        st = prefix.copy()
        for _ in range(block):
            runner.run_episode(st, mode, retain, f"{stream}/{name}/block")
        after = runner.normalised_deficit(runner.continuation_value(st, f"{stream}/{name}/after", n_mc))
        while st.episode < E:
            runner.run_episode(st, "native", True, f"{stream}/{name}/rest")
        terminal = runner.continuation_value(st, f"{stream}/{name}/terminal", n_mc)
        m = dr.trial_metrics(runner, st, terminal, E)
        m["loss_after_block"] = after
        m["return_after_block"] = st.ep_returns[:, fork + block:E].sum(axis=1)
        out[name] = m
    return out


def darkroom_dose(tasks, agent, pcfg: dict) -> dict:
    n_mc = int(pcfg.get("continuation_samples", 8))
    runner = _dr_runner(tasks, agent, pcfg)
    doses = sorted(int(d) for d in pcfg["dose"]["doses"])
    state = runner.new_state()
    out = {}
    for e in range(max(doses)):
        runner.run_episode(state, "search", True, "dose/logger")
        if e + 1 in doses:
            out[f"dose_loss_{e + 1}"] = runner.normalised_deficit(
                runner.continuation_value(state, f"dose/cont{e + 1}", n_mc))
    return out


# --------------------------------------------------------------------------- dispatch

def protocol_a(cfg, tasks, agent, stream="A", **kw):
    fn = bandit_protocol_a if cfg["family"]["kind"] in ("bandit", "anchor_bandit") else darkroom_protocol_a
    return fn(tasks, agent, cfg["family"]["protocols"], stream, **kw)


def protocol_b(cfg, tasks, agent):
    fn = bandit_protocol_b if cfg["family"]["kind"] in ("bandit", "anchor_bandit") else darkroom_protocol_b
    return fn(tasks, agent, cfg["family"]["protocols"])


def protocol_c(cfg, tasks, agent, stream="C"):
    fn = bandit_protocol_c if cfg["family"]["kind"] == "bandit" else darkroom_protocol_c
    return fn(tasks, agent, cfg["family"]["protocols"], stream)


def dose(cfg, tasks, agent):
    fn = bandit_dose if cfg["family"]["kind"] == "bandit" else darkroom_dose
    return fn(tasks, agent, cfg["family"]["protocols"])


def curve_points(cfg) -> list[int]:
    """Observation counts of the matched adaptation curves: the supplied-history lengths
    (bandit pulls / Dark Room episodes). Both H1 selectors score the same counts."""
    p = cfg["family"]["protocols"]
    if cfg["family"]["kind"] in ("bandit", "anchor_bandit"):
        return sorted(int(x) for x in p["offline_lengths"])
    return sorted(int(x) for x in p["offline_episodes"])


def offline_terminal_key(cfg) -> str:
    """Protocol B column used by the offline selector: the longest supplied history (= budget)."""
    p = cfg["family"]["protocols"]
    if cfg["family"]["kind"] in ("bandit", "anchor_bandit"):
        return f"offline_loss_L{max(int(x) for x in p['offline_lengths'])}"
    return f"offline_loss_E{max(int(x) for x in p['offline_episodes'])}"


def sufficient_dose(curve: np.ndarray, doses: list[int], threshold: float, consecutive: int = 2) -> np.ndarray:
    """First dose whose loss is <= threshold at ``consecutive`` successive doses (nan = unresolved)."""
    ok = curve <= threshold
    n = ok.shape[1]
    run = np.ones((ok.shape[0], n - consecutive + 1), dtype=bool)
    for c in range(consecutive):
        run &= ok[:, c: n - consecutive + 1 + c]
    hit = run.any(axis=1)
    first = np.argmax(run, axis=1)
    return np.where(hit, np.asarray(doses, dtype=float)[first], np.nan)
