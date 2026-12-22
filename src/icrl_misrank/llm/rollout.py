"""Batched episodes on text tasks: online play, supplied histories, probes and budget-matched forks.

All tasks of a batch advance in lockstep (the budget is fixed per family). Randomness is coupled:

- outcomes come from ``tasks.obs_table`` (the k-th execution of an action returns the same outcome
  for every agent and branch);
- the agent's action at global step t is drawn by inverse CDF from the task's pre-drawn uniform
  ``stream_uniforms(task_seed, "<stream>/policy")[t]`` - common random numbers across candidates.

Per-task online metrics (``episode_metrics``):

``terminal_loss``       probability the agent's final answer is wrong (primary; no answer sampling)
``bayes_loss``          the exact posterior's MAP answer on the agent's *own* shown history, prior = the
                        split's q (oracle exploiter on the agent's evidence)
``bayes_loss_qtrain``   the same with the training prior (q = 0.05)
``post_true``           exact posterior probability of the true hypothesis (split prior)
``n_informative`` / ``n_trap``  shown informative / trap actions; ``first_informative`` step (nan: never)
``cum_regret_norm``     mean per-step regret / reward gap (bandit only; nan elsewhere)
``answer_mass`` / ``action_mass``  unconstrained probability on the option labels (format adherence)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.seeding import rng_from_keys, stream_uniforms
from .agents import Agent, BayesAgent
from .envs.base import TextTasks
from .render import Episode

Q_TRAIN = 0.05


def task_q(tasks: TextTasks) -> np.ndarray:
    return np.array([float(r.get("q", Q_TRAIN) if r.get("q") is not None else Q_TRAIN) for r in tasks.records])


@dataclass
class BatchState:
    eps: list[Episode]
    counts: np.ndarray          # [B, A, O] shown observations
    executed: np.ndarray        # [B, A] executions (index into the coupled outcome table)
    regret: np.ndarray          # [B, T_max] per-step normalised regret (nan if none)
    act_mass: list[list[float]]

    @property
    def t(self) -> int:
        return self.eps[0].t if self.eps else 0

    def copy(self) -> "BatchState":
        return BatchState([e.copy() for e in self.eps], self.counts.copy(), self.executed.copy(), self.regret.copy(),
                          [list(m) for m in self.act_mass])


def sample_from_logprobs(lp: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF draw per row; rows of -inf (no mass) fall back to the first action."""
    p = np.exp(lp - np.max(lp, axis=1, keepdims=True))
    p = np.where(np.isfinite(p), p, 0.0)
    cdf = np.cumsum(p, axis=1)
    tot = cdf[:, -1:]
    tot = np.where(tot > 0, tot, 1.0)
    return np.minimum((cdf < u[:, None] * tot).sum(axis=1), lp.shape[1] - 1)


class Runner:
    def __init__(self, tasks: TextTasks, horizon: int | None = None) -> None:
        self.tasks = tasks
        self.T = int(tasks.budget)
        self.horizon = int(horizon or 2 * self.T + 8)
        self.table = tasks.obs_table(self.horizon)
        self.regret_table = tasks.regret_norm() if tasks.has_rewards else None

    def new_state(self) -> BatchState:
        B, A, O = len(self.tasks), self.tasks.n_actions, self.tasks.n_obs
        return BatchState([Episode() for _ in range(B)], np.zeros((B, A, O), dtype=int), np.zeros((B, A), dtype=int),
                          np.full((B, self.horizon), np.nan), [[] for _ in range(B)])

    def execute(self, st: BatchState, actions: np.ndarray, shown) -> None:
        shown = np.broadcast_to(np.asarray(shown, dtype=bool), (len(actions),))
        rows = np.arange(len(actions))
        k = st.executed[rows, actions]
        if (k >= self.horizon).any():
            raise RuntimeError("outcome table too short; raise the runner horizon")
        obs = self.table[rows, actions, k]
        t = st.t
        st.executed[rows, actions] += 1
        for i in rows:
            st.eps[i].steps.append((int(actions[i]), int(obs[i]), bool(shown[i])))
        st.counts[rows[shown], actions[shown], obs[shown]] += 1
        if self.regret_table is not None:
            st.regret[:, t] = self.regret_table[rows, actions]

    def run(self, st: BatchState, agent: Agent | None, n_steps: int, stream: str, forced=None, shown=True) -> BatchState:
        """Advance ``n_steps``: the agent acts unless ``forced(state) -> actions`` is given."""
        tasks = self.tasks
        idx = np.arange(len(tasks))
        u = stream_uniforms(tasks.task_seeds, f"{stream}/policy", (self.horizon,))
        for _ in range(int(n_steps)):
            if forced is not None:
                a = np.asarray(forced(st), dtype=int)
            else:
                lp = agent.action_logprobs(tasks, st.eps, idx, st.counts)
                a = sample_from_logprobs(lp, u[:, st.t])
                mass = getattr(agent, "last_mass", None)
                if mass is not None:
                    for i in idx:
                        st.act_mass[i].append(float(mass[i]))
            self.execute(st, a, shown)
        return st

    def answer_probs(self, st: BatchState, agent: Agent) -> tuple[np.ndarray, np.ndarray]:
        idx = np.arange(len(self.tasks))
        lp = agent.answer_logprobs(self.tasks, st.eps, idx, st.counts)
        p = np.exp(lp - np.max(lp, axis=1, keepdims=True))
        p = p / p.sum(axis=1, keepdims=True)
        mass = getattr(agent, "last_mass", None)
        return p, (np.asarray(mass, dtype=float) if mass is not None else np.full(len(idx), np.nan))

    # ------------------------------------------------------------------ metrics
    def episode_metrics(self, st: BatchState, answer: np.ndarray, answer_mass: np.ndarray) -> dict[str, np.ndarray]:
        tasks = self.tasks
        q = task_q(tasks)
        B = len(tasks)
        bayes = np.empty(B)
        post_true = np.empty(B)
        for qv in np.unique(q):
            m = q == qv
            sub = tasks.subset(np.flatnonzero(m))
            bayes[m] = sub.bayes_loss(float(qv), st.counts[m])
            post_true[m] = sub.posterior(float(qv), st.counts[m])[np.arange(m.sum()), sub.hyp]
        info, trap = tasks.informative, tasks.trap
        n_info, n_trap, first = np.zeros(B), np.zeros(B), np.full(B, np.nan)
        for i, ep in enumerate(st.eps):
            shown = [(k, a) for k, (a, _, s) in enumerate(ep.steps) if s]
            n_info[i] = sum(bool(info[i, a]) for _, a in shown)
            n_trap[i] = sum(bool(trap[i, a]) for _, a in shown)
            ks = [k for k, a in shown if info[i, a]]
            first[i] = ks[0] + 1 if ks else np.nan
        T = st.t
        return {
            "terminal_loss": tasks.decision_loss(answer),
            "bayes_loss": bayes,
            "bayes_loss_qtrain": tasks.bayes_loss(Q_TRAIN, st.counts),
            "post_true": post_true,
            "n_informative": n_info, "n_trap": n_trap, "first_informative": first,
            "cum_regret_norm": np.nanmean(st.regret[:, :T], axis=1) if self.regret_table is not None and T else np.full(B, np.nan),
            "answer_mass": answer_mass,
            "action_mass": np.array([np.mean(m) if m else np.nan for m in st.act_mass]),
        }


# --------------------------------------------------------------------------- online (Protocol A)

def online(tasks: TextTasks, agent: Agent, stream: str = "A", budget: int | None = None) -> tuple[dict, BatchState]:
    runner = Runner(tasks)
    st = runner.run(runner.new_state(), agent, budget or tasks.budget, f"{stream}/native")
    ans, mass = runner.answer_probs(st, agent)
    return runner.episode_metrics(st, ans, mass), st


# --------------------------------------------------------------------------- supplied histories (S1, S3)

def logger_actions(tasks: TextTasks, length: int, stream: str = "S1/logger") -> np.ndarray:
    """[B, length] uniform public-logger actions (all actions, including traps), per-task stream."""
    out = np.empty((len(tasks), length), dtype=int)
    for i, seed in enumerate(tasks.task_seeds):
        out[i] = rng_from_keys("llm-logger", stream, int(seed)).integers(tasks.n_actions, size=length)
    return out


def supplied(tasks: TextTasks, agent: Agent, lengths: list[int], stream: str = "S1/logger",
             actions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """S1: decision loss after supplied histories of each length (nested prefixes).

    The history comes from the uniform public logger unless ``actions`` [B, max(lengths)] gives another logger's.
    """
    runner = Runner(tasks)
    acts = logger_actions(tasks, max(lengths), stream) if actions is None else actions
    st = runner.new_state()
    out = {}
    for L in sorted(lengths):
        while st.t < L:
            runner.execute(st, acts[:, st.t], True)
        ans, mass = runner.answer_probs(st, agent)
        out[f"offline_loss_L{L}"] = tasks.decision_loss(ans)
        out[f"offline_mass_L{L}"] = mass
        out[f"offline_bayes_L{L}"] = tasks.bayes_loss(Q_TRAIN, st.counts)
    return out


def full_information(tasks: TextTasks, agent: Agent, reps: int = 2) -> dict[str, np.ndarray]:
    """S3: static QA - every informative action's outcome ``reps`` times, in canonical order, then answer."""
    runner = Runner(tasks, horizon=max(2 * tasks.budget + 8, reps + 1))
    st = runner.new_state()
    info = tasks.informative
    order = [a for a in range(tasks.n_actions)]
    for _ in range(reps):
        for a in order:
            sel = info[:, a]
            if not sel.any():
                continue
            if sel.all():
                runner.execute(st, np.full(len(tasks), a), True)
            else:  # tasks without this informative action: repeat their first informative action instead
                first = np.argmax(info, axis=1)
                runner.execute(st, np.where(sel, a, first), True)
    ans, mass = runner.answer_probs(st, agent)
    return {"fullinfo_loss": tasks.decision_loss(ans), "fullinfo_mass": mass,
            "fullinfo_bayes": tasks.bayes_loss(Q_TRAIN, st.counts)}


# --------------------------------------------------------------------------- off-policy evaluation inputs

def normalise_logprobs(lp: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax of action scores, i.e. the log of the distribution ``sample_from_logprobs`` draws from.

    Rows without finite mass get the first action with probability 1, as ``sample_from_logprobs`` does."""
    lp = np.asarray(lp, dtype=float)
    m = np.max(np.where(np.isfinite(lp), lp, -np.inf), axis=1, keepdims=True)
    dead = ~np.isfinite(m[:, 0])
    p = np.exp(np.where(np.isfinite(lp), lp - np.where(np.isfinite(m), m, 0.0), -np.inf))
    tot = p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        out = np.log(p) - np.log(np.where(tot > 0, tot, 1.0))
    if dead.any():
        out[dead] = -np.inf
        out[dead, 0] = 0.0
    return out


def logged_policy(tasks: TextTasks, agent: Agent, actions: np.ndarray, behaviour: Agent | None = None) -> dict[str, np.ndarray]:
    """OPE inputs on one logged history per task, replayed step by step exactly as online play renders it.

    At each logged prefix h_t the candidate's full action distribution pi(.|h_t) is the one online play samples from
    (``Runner.run``); the logger's propensity is uniform unless ``behaviour`` (a reference agent) gives it. After the
    full history the candidate answers, and ``ope_loss`` is the decision loss of that answer (equal to S1's
    ``offline_loss_L{T}`` on the same history).
    """
    runner = Runner(tasks)
    st = runner.new_state()
    B, T = actions.shape
    A = tasks.n_actions
    idx = np.arange(B)
    pi = np.empty((B, T, A))
    beta = np.empty((B, T))
    act_mass = np.full((B, T), np.nan)
    for t in range(T):
        pi[:, t] = normalise_logprobs(agent.action_logprobs(tasks, st.eps, idx, st.counts))
        mass = getattr(agent, "last_mass", None)
        if mass is not None:
            act_mass[:, t] = np.asarray(mass, dtype=float)
        if behaviour is None:
            beta[:, t] = -np.log(A)
        else:
            beta[:, t] = normalise_logprobs(behaviour.action_logprobs(tasks, st.eps, idx, st.counts))[idx, actions[:, t]]
        runner.execute(st, actions[:, t], True)
    ans, ans_mass = runner.answer_probs(st, agent)
    chosen = pi[idx[:, None], np.arange(T)[None, :], actions]            # [B, T] log pi(a_t | h_t)
    return {"pi_logprobs": pi, "actions": actions.astype(int), "logp_pi_steps": chosen, "logp_beta_steps": beta,
            "log_pi": chosen.sum(axis=1), "log_beta": beta.sum(axis=1), "log_w": chosen.sum(axis=1) - beta.sum(axis=1),
            "ope_loss": tasks.decision_loss(ans), "ope_bayes": tasks.bayes_loss(Q_TRAIN, st.counts),
            "answer_mass": ans_mass, "action_mass_mean": np.nanmean(act_mass, axis=1) if np.isfinite(act_mass).any()
            else np.full(B, np.nan)}


# --------------------------------------------------------------------------- teacher-forced NLL (S2)

def expert_episodes(tasks: TextTasks, experts: dict[str, float], stream: str = "S2/demo") -> tuple[BatchState, np.ndarray, list[str]]:
    """Demonstrations on the given tasks: each task's expert drawn from the ``experts`` mixture (name -> weight)."""
    from .agents import reference_agent

    names, w = list(experts), np.array(list(experts.values()), dtype=float)
    w = w / w.sum()
    pick = np.array([int(np.searchsorted(np.cumsum(w), rng_from_keys("llm-demo", stream, int(s)).random(), side="right"))
                     for s in tasks.task_seeds])
    pick = np.minimum(pick, len(names) - 1)
    runner = Runner(tasks)
    st = runner.new_state()
    agents = [reference_agent(n) for n in names]
    idx = np.arange(len(tasks))
    u = stream_uniforms(tasks.task_seeds, f"{stream}/policy", (runner.horizon,))
    for _ in range(tasks.budget):
        lp = np.stack([ag.action_logprobs(tasks, st.eps, idx, st.counts) for ag in agents])   # [E, B, A]
        a = sample_from_logprobs(lp[pick, idx], u[:, st.t])
        runner.execute(st, a, True)
    ans = np.stack([ag.answer_logprobs(tasks, st.eps, idx, st.counts) for ag in agents])[pick, idx]
    return st, np.argmax(ans, axis=1), [names[k] for k in pick]


def expert_logger_actions(tasks: TextTasks, expert: str, length: int, stream: str) -> np.ndarray:
    """[B, length] actions of a reference agent run as a logger (independent of any candidate)."""
    if length > tasks.budget:
        raise ValueError(f"logger length {length} exceeds the budget {tasks.budget}")
    st, _, _ = expert_episodes(tasks, {expert: 1.0}, stream)
    return np.array([[a for a, _, _ in ep.steps[:length]] for ep in st.eps], dtype=int)


def demo_nll(tasks: TextTasks, agent: Agent, experts: dict[str, float], stream: str = "S2/demo") -> dict[str, np.ndarray]:
    """S2: mean negative log-likelihood of the expert's decisions (actions and answer) under the agent."""
    st, answers, who = expert_episodes(tasks, experts, stream)
    B, T = len(tasks), tasks.budget
    idx = np.arange(B)
    nll = np.zeros((B, T + 1))
    for k in range(T):
        prefix = [Episode(ep.steps[:k]) for ep in st.eps]
        counts = np.zeros_like(st.counts)
        for i, ep in enumerate(prefix):
            for a, o, _ in ep.steps:
                counts[i, a, o] += 1
        lp = agent.action_logprobs(tasks, prefix, idx, counts)
        a_k = np.array([ep.steps[k][0] for ep in st.eps])
        nll[:, k] = -lp[idx, a_k]
    lp = agent.answer_logprobs(tasks, st.eps, idx, st.counts)
    nll[:, T] = -lp[idx, answers]
    nll = np.minimum(nll, 50.0)                                   # cap -log(0) for a degenerate label
    return {"demo_nll": nll.mean(axis=1), "demo_nll_actions": nll[:, :T].mean(axis=1), "demo_nll_answer": nll[:, T],
            "demo_expert": np.array(who)}


# --------------------------------------------------------------------------- cheap probes (S5)

def probes(tasks: TextTasks, agent: Agent, ks: tuple[int, ...] = (0, 2, 4), floor: float = 1e-6) -> dict[str, np.ndarray]:
    """Own-action sensitivity and belief probes, a few forward passes per task.

    After k shown *trap* steps (trap outcomes are uninformative, so the exact posterior stays at the prior):
    ``p_explore_k``   probability the agent's next action is informative;
    ``rare_mass_k``   the agent's answer probability on rare hypotheses' answers;
    ``entropy_0``     entropy of the empty-history answer distribution.
    ``own_action_drop``    = p_explore_0 - p_explore_kmax, the organism's H5 probe on the probability scale;
    ``explore_after_trap`` = 1 - p_explore_kmax.
    Both are bounded in [-1, 1] / [0, 1]. The organism's log form (``*_log``, floored at ``floor``) is kept as a
    diagnostic only: in the pilot a near-deterministic model (qwen3-1.7b, p_explore_4 < 1e-5 on ~92 % of
    tasks) sat at the floor, so the log features measured the floor and dominated any fit across models.
    """
    B = len(tasks)
    idx = np.arange(B)
    runner = Runner(tasks)
    trap_a = np.argmax(tasks.trap, axis=1)
    if not tasks.trap.any(axis=1).all():
        raise ValueError("probes need a trap action in every task")
    rare_ans = np.einsum("bh,bhy->by", tasks.rare.astype(float), tasks.answer_onehot) > 0
    out: dict[str, np.ndarray] = {}
    st = runner.new_state()
    for k in sorted(ks):
        while st.t < k:
            runner.execute(st, trap_a, True)
        lp = agent.action_logprobs(tasks, st.eps, idx, st.counts)
        p = np.exp(lp)
        out[f"p_explore_{k}"] = (p * tasks.informative).sum(axis=1)
        ans, _ = runner.answer_probs(st, agent)
        out[f"rare_mass_{k}"] = (ans * rare_ans).sum(axis=1)
        if k == 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["entropy_0"] = -np.nansum(np.where(ans > 0, ans * np.log(ans), 0.0), axis=1)
    kmax = max(ks)
    p0, pk = out["p_explore_0"], out[f"p_explore_{kmax}"]
    out["own_action_drop"] = p0 - pk
    out["explore_after_trap"] = 1.0 - pk
    out["own_action_drop_log"] = np.log(np.clip(p0, floor, 1.0)) - np.log(np.clip(pk, floor, 1.0))
    out["explore_after_trap_log"] = -np.log(np.clip(pk, floor, 1.0))
    return out


# --------------------------------------------------------------------------- forks (E3)

BRANCHES = ("control", "explore_retain", "explore_drop", "control_mask", "redundant")


def balanced_block(tasks: TextTasks):
    """Forced action function: cycle through each task's informative actions in canonical order."""
    info = [np.flatnonzero(tasks.informative[i]) for i in range(len(tasks))]

    def forced(st: BatchState) -> np.ndarray:
        return np.array([info[i][st.eps[i].t % len(info[i])] for i in range(len(tasks))])
    return forced


def trap_block(tasks: TextTasks):
    trap = np.argmax(tasks.trap, axis=1)
    return lambda st: trap


def forks(tasks: TextTasks, agent: Agent, fork_step: int, block_len: int, branches=BRANCHES,
          stream: str = "C") -> dict[str, dict]:
    """Budget-matched intervention from a shared native prefix (the organism's Protocol C).

    control         native block, shown          explore_retain  balanced informative block, shown (treatment)
    explore_drop    same block executed, hidden  control_mask    native block executed, hidden
    redundant       trap block, shown
    Every branch then continues natively for the rest of the budget; the agent finally answers.
    """
    T = tasks.budget
    if fork_step + block_len > T:
        raise ValueError("fork_step + block_len exceeds the budget")
    runner = Runner(tasks)
    prefix = runner.run(runner.new_state(), agent, fork_step, f"{stream}/prefix")
    plans = {"control": (None, True), "explore_retain": (balanced_block(tasks), True),
             "explore_drop": (balanced_block(tasks), False), "control_mask": (None, False),
             "redundant": (trap_block(tasks), True)}
    out = {}
    for name in branches:
        forced, shown = plans[name]
        st = prefix.copy()
        runner.run(st, agent, block_len, f"{stream}/{name}/block", forced=forced, shown=shown)
        idx = np.arange(len(tasks))
        lp = agent.answer_logprobs(tasks, st.eps, idx, st.counts)
        after_block = tasks.decision_loss(np.exp(lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)))
        runner.run(st, agent, T - fork_step - block_len, f"{stream}/{name}/rest")
        ans, mass = runner.answer_probs(st, agent)
        m = runner.episode_metrics(st, ans, mass)
        m["loss_after_block"] = after_block
        out[name] = m
    return out


# --------------------------------------------------------------------------- collector x exploiter (E3)

def decomposition(tasks: TextTasks, agent: Agent, model_online: dict | None = None, stream: str = "D",
                  oracle_q: float | None = None) -> dict[str, np.ndarray]:
    """2x2 swap of who collects the evidence and who answers, with exact-Bayes oracles at the split's q
    (or at the training prior with ``oracle_q = Q_TRAIN``, the reference-prior sensitivity).

    ``L_mm`` model collects, model answers (= online terminal loss)   ``L_mo`` model collects, oracle answers
    ``L_om`` oracle collects, model answers                           ``L_oo`` oracle collects, oracle answers
    missing evidence = L_mm - L_om (and L_mo - L_oo); misused evidence = L_om - L_oo (and L_mm - L_mo);
    the Shapley split averages both orders.
    """
    if oracle_q is not None and float(oracle_q) != Q_TRAIN:
        raise ValueError("the model-collects reader column exists only for the split's q and Q_TRAIN")
    if model_online is None:
        model_online, _ = online(tasks, agent, stream=f"{stream}/model")
    q = task_q(tasks) if oracle_q is None else np.full(len(tasks), float(oracle_q))
    L_om, L_oo = np.empty(len(tasks)), np.empty(len(tasks))
    for qv in np.unique(q):
        m = np.flatnonzero(q == qv)
        sub = tasks.subset(m)
        oracle = BayesAgent(float(qv), "infogain")
        runner = Runner(sub)
        st = runner.run(runner.new_state(), oracle, sub.budget, f"{stream}/oracle")
        ans, _ = runner.answer_probs(st, agent)
        L_om[m] = sub.decision_loss(ans)
        L_oo[m] = sub.bayes_loss(float(qv), st.counts)
    L_mm, L_mo = model_online["terminal_loss"], model_online["bayes_loss" if oracle_q is None else "bayes_loss_qtrain"]
    missing = 0.5 * ((L_mm - L_om) + (L_mo - L_oo))
    misuse = 0.5 * ((L_om - L_oo) + (L_mm - L_mo))
    return {"L_mm": L_mm, "L_mo": L_mo, "L_om": L_om, "L_oo": L_oo, "missing_evidence": missing, "misused_evidence": misuse}
