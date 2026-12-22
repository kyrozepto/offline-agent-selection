"""Agents: the LLM policy and the exact-Bayes reference policies.

An agent maps the current episodes of a batch of tasks to log-probabilities over the *canonical*
actions (``action_logprobs``) and answers (``answer_logprobs``); the rollout samples from them with
coupled uniforms. Reference agents read the shown-observation counts directly:

``bayes_infogain_q<q>[_e<eps>]``  greedy expected information gain about the answer under prior q, mixed
                          with eps uniform actions; MAP answer. The Bayes-optimal *collector* (oracle
                          collector at q = the split's q; the sft_infogain expert at q = 0.05).
``bayes_greedy_q<q>_e<eps>``  MAP-confirming policy (the believer's preferred action; the trap while it
                          believes the common hypothesis) mixed with eps uniform actions; MAP answer.
                          The sft_greedy expert (~ the organism's dpt_learners).
``uniform``               uniform over all actions (the public logger of S1); MAP answer under q = 0.05.

The LLM agent renders a prompt per task and reads label log-probabilities from a backend.
"""
from __future__ import annotations

import re

import numpy as np

from .envs.base import TextTasks
from .render import Episode, Renderer, option_labels


def onehot_log(idx: np.ndarray, n: int) -> np.ndarray:
    out = np.full((len(idx), n), -np.inf)
    out[np.arange(len(idx)), idx] = 0.0
    return out


class Agent:
    name = "agent"

    def action_logprobs(self, tasks: TextTasks, eps: list[Episode], idx: np.ndarray, counts: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def answer_logprobs(self, tasks: TextTasks, eps: list[Episode], idx: np.ndarray, counts: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class BayesAgent(Agent):
    """Exact-posterior reference agent (see module doc)."""

    def __init__(self, q_prior: float, policy: str = "infogain", eps: float = 0.0, answer: str = "map") -> None:
        if policy not in ("infogain", "greedy", "uniform"):
            raise ValueError(policy)
        self.q, self.policy, self.eps, self.answer = float(q_prior), policy, float(eps), answer
        self.name = f"bayes_{policy}_q{q_prior:g}" + (f"_e{eps:g}" if eps else "")

    def action_logprobs(self, tasks, eps, idx, counts):
        sub = tasks.subset(idx)
        c = counts[idx]
        A = tasks.n_actions
        if self.policy == "uniform":
            return np.full((len(idx), A), -np.log(A))
        if self.policy == "infogain":
            g = sub.eig(self.q, c)
            best = np.argmax(g >= g.max(axis=1, keepdims=True) - 1e-12, axis=1)
            if not self.eps:
                return onehot_log(best, A)
            p = np.full((len(idx), A), self.eps / A)
            p[np.arange(len(idx)), best] += 1.0 - self.eps
            return np.log(p)
        act = sub.family.confirm_action(sub, sub.posterior(self.q, c))
        p = np.full((len(idx), A), self.eps / A)
        p[np.arange(len(idx)), act] += 1.0 - self.eps
        with np.errstate(divide="ignore"):
            return np.log(p)

    def answer_logprobs(self, tasks, eps, idx, counts):
        sub = tasks.subset(idx)
        if self.answer == "posterior":
            with np.errstate(divide="ignore"):
                return np.log(sub.answer_posterior(self.q, counts[idx]))
        with np.errstate(divide="ignore"):
            return np.log(sub.bayes_answer(self.q, counts[idx]))


_REF = re.compile(r"^bayes_(infogain|greedy|uniform)_q([0-9.]+)(?:_e([0-9.]+))?$")


def reference_agent(name: str) -> BayesAgent:
    if name == "uniform":
        return BayesAgent(0.05, "uniform")
    m = _REF.match(name)
    if not m:
        raise ValueError(f"unknown reference agent {name!r}")
    return BayesAgent(float(m.group(2)), m.group(1), float(m.group(3) or 0.0))


class LLMAgent(Agent):
    """A language model as a policy over option labels.

    ``think_budget > 0`` lets a thinking model (Qwen3-style ``<think>`` template) reason for up to that many
    tokens before every decision; the label is then scored after the closed thought.
    """

    def __init__(self, backend, renderer: Renderer, think_budget: int = 0, name: str = "llm") -> None:
        self.backend, self.renderer, self.think_budget, self.name = backend, renderer, int(think_budget), name
        self.mass_log: list[float] = []

    def _prompts(self, tasks, eps, idx, kind):
        prompts = [self.renderer.render(tasks, int(i), eps[int(i)], kind) for i in idx]
        if self.think_budget > 0:
            thoughts = self.backend.generate(prompts, self.think_budget, stop=["</think>"])
            fixed = []
            for p, t in zip(prompts, thoughts):
                t = t if t.lstrip().startswith("<think>") else "<think>\n" + t
                fixed.append(p + t.rstrip() + "\n</think>\n\n")
            prompts = fixed
        return prompts

    def _score(self, tasks, eps, idx, kind):
        prompts = self._prompts(tasks, eps, idx, kind)
        labels = []
        for i in idx:
            acts, ans = option_labels(tasks, int(i))
            labels.append([self.renderer.label_text(x) for x in (acts if kind == "action" else ans)])
        res = self.backend.choice_logprobs(prompts, labels)
        self.mass_log.extend(float(m) for m in res.label_mass)
        return res.logprobs, res.label_mass

    def action_logprobs(self, tasks, eps, idx, counts):
        lp, self.last_mass = self._score(tasks, eps, idx, "action")
        return lp[:, : tasks.n_actions]

    def answer_logprobs(self, tasks, eps, idx, counts):
        lp, self.last_mass = self._score(tasks, eps, idx, "answer")
        return lp[:, : tasks.n_answers]
