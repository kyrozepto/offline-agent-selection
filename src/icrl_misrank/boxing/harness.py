"""BoxingGym episodes for the offline-vs-online study (docs/16).

Reproduces BoxingGym's ``iterative_experiment`` / ``evaluate`` protocol (run_experiment.py at the pinned commit)
with two changes needed here:

* the agent talks to any OpenAI-compatible endpoint (vLLM serves one), not only gpt-4o / claude;
* an *offline* episode writes a logger's designs into the same chat history as assistant ``<observe>`` turns,
  so the online and offline prompts differ only in who chose the experiments.

Assistant ``<thought>`` text is stripped from the history in both modes (BoxingGym has this line commented out),
so a supplied history and a self-collected one look the same to the model.

The environment objects come from BoxingGym itself (``boxing_gym_root`` on ``sys.path``); this module never
imports torch or vLLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

OBS_RE = re.compile(r"<observe>(.*?)</observe>", re.DOTALL)
ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
THOUGHT_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL)
MAX_TRIES = 4   # as BoxingGym


def design_text(x: Any) -> str:
    """A sampled design as an agent would type it inside <observe> tags."""
    if isinstance(x, np.ndarray):
        return "[" + ", ".join(f"{v:.4g}" for v in x.ravel()) + "]"
    if isinstance(x, (tuple, list)):
        return ", ".join(design_text(v) if isinstance(v, np.ndarray) else str(v) for v in x)
    return str(x)


@dataclass
class Chat:
    """OpenAI-compatible chat agent with BoxingGym's prompts and retry rules."""
    client: Any                       # openai.OpenAI(base_url=..., api_key=...) or a test double
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    extra_body: dict | None = None    # e.g. {"chat_template_kwargs": {"enable_thinking": False}} for Qwen3
    merge_system: bool = False        # templates without a system role: prepend it to the first user turn
    messages: list = field(default_factory=list)
    n_calls: int = 0
    n_retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    n_truncated: int = 0              # replies cut at max_tokens

    def system(self, text: str) -> None:
        self.messages = [{"role": "system", "content": text}]

    def _complete(self, messages: list) -> str:
        self.n_calls += 1
        kw = {"extra_body": self.extra_body} if self.extra_body else {}
        if self.merge_system and messages and messages[0]["role"] == "system" and len(messages) > 1:
            first = messages[1]
            messages = [{"role": first["role"], "content": messages[0]["content"] + "\n\n" + first["content"]},
                        *messages[2:]]
        r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                temperature=self.temperature, max_tokens=self.max_tokens, **kw)
        if getattr(r, "usage", None) is not None:
            self.prompt_tokens += r.usage.prompt_tokens or 0
            self.completion_tokens += r.usage.completion_tokens or 0
        self.n_truncated += r.choices[0].finish_reason == "length"
        return r.choices[0].message.content or ""

    def _ask(self, prompt: str, pattern: re.Pattern, retry_text: str, keep: bool) -> str | None:
        msgs = list(self.messages)
        parsed = None
        for _ in range(MAX_TRIES):
            msgs.append({"role": "user", "content": prompt})
            reply = self._complete(msgs)
            msgs.append({"role": "assistant", "content": THOUGHT_RE.sub("", reply).strip()})
            m = pattern.search(reply)
            parsed = m.group(1).strip() if m else None
            if parsed is not None and re.search(r"[0-9]", parsed) and "done" not in parsed:
                break
            parsed, prompt = None, retry_text
            self.n_retries += 1
        if keep:
            self.messages = msgs
        else:
            self.last_exchange = msgs
        return parsed

    def act(self, last_result: Any | None) -> str | None:
        prefix = "" if last_result is None else f"Result: {last_result}\n"
        prompt = (f"{prefix}Think about where to observe next. Articulate your strategy for choosing measurements in "
                  "<thought>.\nProvide a new measurement point in the format:\n<thought>your thought</thought>\n"
                  "<observe> your observation</observe>\nMake an observation now.")
        retry = ("Please stick to the specified format and respond using <observe> tags. Continue making observations "
                 "even if you think you have an accurate estimate. Your previous response was not valid.")
        return self._ask(prompt, OBS_RE, retry, keep=True)

    def supply(self, last_result: Any | None, design: str) -> None:
        """Write a logger's design into the history as if the agent had chosen it (offline mode)."""
        prefix = "" if last_result is None else f"Result: {last_result}\n"
        self.messages += [{"role": "user", "content": prefix + "Make an observation now."},
                          {"role": "assistant", "content": f"<observe>{design}</observe>"}]

    def predict(self, question: str) -> str | None:
        retry = ("Please stick to the specified format and respond using <answer> tags. Make assumptions and provide "
                 "your best guess. Your previous response was not valid.")
        return self._ask(question + "\nAnswer in the following format:\n<answer>your answer</answer>.", ANS_RE, retry,
                         keep=False)       # BoxingGym drops every evaluation turn from the history

    def probability(self) -> float | None:
        """Follow-up to the last 0/1 evaluation answer: the agent's probability that the answer is 1.

        Asked after BoxingGym's own question and answer, inside the same (discarded) evaluation exchange, so the 0/1
        answer and its score are unchanged; the probability gives a Brier score, a proper scoring rule.
        """
        msgs = list(getattr(self, "last_exchange", self.messages)) + [{"role": "user", "content": PROB_PROMPT}]
        for _ in range(2):
            reply = self._complete(msgs)
            p = parse_probability(reply)
            if p is not None:
                return p
            msgs += [{"role": "assistant", "content": THOUGHT_RE.sub("", reply).strip()},
                     {"role": "user", "content": PROB_RETRY}]
            self.n_retries += 1
        return None


PROB_PROMPT = ("How likely is it that the correct answer to this question is 1? Give a probability between 0 and 1 in "
               "the following format:\n<answer>your probability</answer>.")
PROB_RETRY = ("Please respond with a single number between 0 and 1 inside <answer> tags. Your previous response was "
              "not valid.")


def parse_probability(reply: str) -> float | None:
    m = ANS_RE.search(reply)
    if not m:
        return None
    text = m.group(1)
    num = re.search(r"[-+]?\d*\.?\d+", text)
    if not num:
        return None
    v = float(num.group(0)) / (100 if "%" in text else 1)
    return v if 0.0 <= v <= 1.0 else None


@dataclass
class Episode:
    mode: str                         # "online", "offline" or "shuffled"
    designs: list
    results: list
    successes: list
    predictions: list
    truths: list
    errors: list                      # per question: 0/1 or squared error, None if the answer did not parse
    questions: list                   # the evaluation questions as shown (without the final-result preamble)
    probabilities: list | None        # 0/1 goals: the agent's P(answer = 1) per question (None if unparsed)
    score: tuple | None               # the goal's own aggregate, None if any answer did not parse
    data: Any                         # env.get_data() after the experiments (for the exact swap, computed later)
    n_calls: int
    n_retries: int
    prompt_tokens: int
    completion_tokens: int
    n_truncated: int


def run_design(env, design: str | None) -> tuple[Any, bool]:
    """``env.run_experiment`` that turns a crash on a malformed design into an invalid-design reply.

    Most environments return ``(error text, False)`` for a bad design, but some raise instead (hyperbolic
    discounting: ``float('1] (person chose ...)')``), which would end the whole episode.
    """
    if design is None:
        return "invalid", False
    try:
        return env.run_experiment(design)
    except Exception as e:  # noqa: BLE001 - the agent is told, as for any invalid design
        return f"Error: the input could not be parsed ({type(e).__name__}). Use the specified format.", False


def question_errors(goal, predictions: list, truths: list, kind: str = "mse") -> list:
    """Per-question errors with the goal's own parser: 0/1 for choice goals, squared error otherwise.

    BoxingGym scores a whole list at once and fails on any unparseable answer (``None``, or text where a number is
    expected), and its goals disagree on direction (accuracy for some, 1 - accuracy or MSE for others). Scoring one
    question at a time keeps every parseable answer and records the rest as ``None`` (a format failure).
    """
    import contextlib
    import io

    errs = []
    for p, t in zip(predictions, truths):
        if p is None:
            errs.append(None)
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                v = float(np.ravel(goal.evaluate_predictions([p], [t])[0])[0])
        except Exception:  # noqa: BLE001 - the goal's parser rejected the answer
            errs.append(None)
            continue
        errs.append(None if not np.isfinite(v) else 1.0 - v if kind == "accuracy" else v)
    return errs


def run_episode(goal, agent: Chat, n_experiments: int, n_evals: int, include_prior: bool = True,
                logger: Callable[[Any], Any] | None = None, kind: str = "mse", shuffle: bool = False,
                ask_prob: bool = False) -> Episode:
    """One BoxingGym episode on a freshly reset ``goal.env``.

    ``logger`` maps the environment to the next design (offline mode); ``None`` lets the agent choose (online).
    ``shuffle`` (with a logger) permutes the outcomes across the logger's designs before they are written into the
    history: the feedback-sensitivity control (same designs and outcome values as offline, broken pairing).
    ``ask_prob`` asks for P(answer = 1) after each 0/1 answer. The evaluation questions are drawn after the
    experiments, as in BoxingGym, from the goal's own generator.
    """
    env = goal.env
    agent.system(goal.get_system_message(include_prior))
    designs, results, successes = [], [], []
    last = None
    if logger is None:
        for _ in range(n_experiments):
            design = agent.act(last)
            res, ok = run_design(env, design)
            tries = 1
            while not ok and tries < MAX_TRIES:
                design = agent._ask(str(res), OBS_RE, str(res), keep=True)
                res, ok = run_design(env, design)
                tries += 1
            designs.append(design)
            results.append(res)
            successes.append(bool(ok))
            last = res
        data = env.get_data()
    else:
        for _ in range(n_experiments):     # same RNG order as an interleaved run: design, outcome, design, ...
            design = design_text(logger(env))
            res, ok = run_design(env, design)
            designs.append(design)
            results.append(res)
            successes.append(bool(ok))
        data = env.get_data()
        if shuffle and len(data) == len(results) > 1:
            perm = np.random.permutation(len(results))
            results = [results[i] for i in perm]
            data = [list(d[:-1]) + [r] for d, r in zip(data, results)]   # the outcome is last in every env
        for design, res in zip(designs, results):
            agent.supply(last, design)
            last = res
    final = f"The final result is {last}." if n_experiments else (
        "You cannot make observations now. Make assumptions and provide your best guess to the following query.")
    goal.eval_pointer = 0
    preds, truths, questions, probs = [], [], [], []
    for _ in range(n_evals):
        q, gt = goal.get_goal_eval_question(include_prior)
        questions.append(q)
        preds.append(agent.predict(final + "\n" + q))
        truths.append(gt)
        if ask_prob:
            probs.append(agent.probability() if preds[-1] is not None else None)
    errors = question_errors(goal, preds, truths, kind)
    score = None
    if all(e is not None for e in errors):
        try:
            score = goal.evaluate_predictions(preds, truths)
        except Exception:  # noqa: BLE001
            score = None
    mode = "online" if logger is None else "shuffled" if shuffle else "offline"
    return Episode(mode, designs, results, successes, preds, truths, errors, questions,
                   probs if ask_prob else None, score, data, agent.n_calls, agent.n_retries, agent.prompt_tokens,
                   agent.completion_tokens, agent.n_truncated)


def task_fingerprint(goal, n_evals: int, include_prior: bool = True) -> str:
    """Hash of a task's evaluation questions and answers; equal fingerprints mean the same task."""
    import hashlib

    goal.eval_pointer = 0
    qa = [goal.get_goal_eval_question(include_prior) for _ in range(n_evals)]
    goal.eval_pointer = 0
    return hashlib.sha1(repr([(q, str(a)) for q, a in qa]).encode()).hexdigest()[:12]


def random_logger(env) -> Any:
    return env.sample_random_input()


def make_task(env_cls, goal_cls, params: dict, seed: int, n_evals: int, include_prior: bool = True):
    """A task template: environment parameters and evaluation questions fixed by ``seed``.

    BoxingGym goals cache their evaluation points with the ground truth computed from the parameters current at
    the time, and ``env.reset()`` draws new parameters without clearing that cache. Reusing a goal across tasks
    therefore scores later tasks against stale answers. Here every task builds its own env and goal, fills the
    evaluation cache once, and each episode runs on a deep copy, so the online and offline episodes of a task see
    the same parameters and the same questions.
    """
    import copy
    import random

    random.seed(seed)
    np.random.seed(seed)
    env = env_cls(**params)
    env.reset()
    goal = goal_cls(env)
    goal.eval_pointer = 0
    for _ in range(n_evals):
        goal.get_goal_eval_question(include_prior)
    goal.eval_pointer = 0
    return lambda: copy.deepcopy(goal)      # a fresh (goal, goal.env) pair per episode
