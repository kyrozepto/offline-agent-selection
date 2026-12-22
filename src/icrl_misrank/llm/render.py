"""Episodes -> prompts.

An episode is the list of executed steps ``(action, observation, shown)``. A step that is executed
but not *shown* (the fork controls ``explore_drop`` / ``control_mask``) consumes budget and its coupled
outcome but is absent from the transcript; the step counter in the text still reports the true number
of steps taken (budget matching).

Two prompt styles, chosen per model (configs/llm/zoo/*.yaml):

``chat``  the tokenizer's chat template: the intro and every observation are user turns, every action
          is an assistant turn holding a single option letter. Scoring reads the first assistant token.
          Qwen3-style templates get ``enable_thinking=False`` unless a thinking budget is set.
``base``  plain text for base models and the controlled pool (Qwen3-1.7B-Base); append-only, so a
          whole episode is one sequence and SFT / GRPO read every decision's log-probability from a
          single forward pass::

              <system>

              <intro>

              Step 1 of 6. Action: C
              Test for Varnic fever: negative.
              Step 2 of 6. Action: A
              ...
              Final answer: 2

A family may add a running tally after each observation (``tally_text``; text_bandit's per-lever pulls
and points). It counts shown steps only, so hidden fork steps stay absent.

Supplied histories (S1, S2, S3) use exactly the same rendering as the agent's own episodes, as the
organism's Protocol B fed logger histories through the same context format.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .envs.base import ACTION_LABELS, ANSWER_LABELS, TextTasks


@dataclass
class Episode:
    steps: list[tuple[int, int, bool]] = field(default_factory=list)   # (action, outcome, shown)

    @property
    def t(self) -> int:
        return len(self.steps)

    def copy(self) -> "Episode":
        return Episode(list(self.steps))


def option_labels(tasks: TextTasks, i: int) -> tuple[list[str], list[str]]:
    """Display labels of the canonical actions / answers of task ``i``."""
    acts = [ACTION_LABELS[int(p)] for p in tasks.action_pos[i]]
    ans = [ANSWER_LABELS[int(p)] for p in tasks.answer_pos[i]]
    return acts, ans


class Renderer:
    """Turns (task, episode, decision kind) into a prompt string for one model.

    ``tokenizer`` is needed for ``style='chat'`` with a real chat template; without one a neutral
    tagged format is used (tests, fake backend). ``system='merge'`` folds the system text into the
    first user turn (templates without a system role).
    """

    def __init__(self, style: str = "chat", tokenizer=None, system: str = "separate", thinking: bool = False,
                 prior_hint: bool = False, chat_kwargs: dict | None = None) -> None:
        if style not in ("chat", "base"):
            raise ValueError(f"style must be chat or base, got {style!r}")
        self.style, self.tokenizer, self.system, self.thinking = style, tokenizer, system, thinking
        self.prior_hint = prior_hint
        self.chat_kwargs = dict(chat_kwargs or {})

    # ------------------------------------------------------------------ labels
    def label_text(self, label: str) -> str:
        """The text scored for an option label right after the prompt."""
        return label if self.style == "chat" else f" {label}"

    # ------------------------------------------------------------------ content
    def _intro(self, tasks: TextTasks, i: int) -> str:
        fam = tasks.family
        acts, ans = option_labels(tasks, i)
        text = fam.intro(tasks.records[i], acts, ans, tasks.budget)
        if self.prior_hint:
            text += "\n" + fam.prior_hint()
        return text

    @staticmethod
    def _observation(fam, rec: dict, a: int, o: int, seen: list[tuple[int, int]]) -> str:
        """The observation text, followed by the family's running tally of the shown steps (if it has one)."""
        tally = fam.tally_text(rec, seen)
        return fam.obs_text(rec, a, o) + (f"\n{tally}" if tally else "")

    def turns(self, tasks: TextTasks, i: int, ep: Episode, kind: str) -> list[tuple[str, str]]:
        """Dialogue turns ``(role, text)``; the last turn is the user's question for ``kind``."""
        fam, rec, T = tasks.family, tasks.records[i], tasks.budget
        acts, _ = option_labels(tasks, i)
        out: list[tuple[str, str]] = [("system", fam.system_text())]
        pending = self._intro(tasks, i)
        seen: list[tuple[int, int]] = []
        for k, (a, o, shown) in enumerate(ep.steps):
            if not shown:
                continue
            out.append(("user", pending + "\n\n" + fam.step_question(k + 1, T)))
            out.append(("assistant", acts[a]))
            seen.append((a, o))
            pending = self._observation(fam, rec, a, o, seen)
        if kind == "action":
            out.append(("user", pending + "\n\n" + fam.step_question(ep.t + 1, T)))
        elif kind == "answer":
            q = fam.answer_question(T) if ep.t >= T else (
                f"You have taken {ep.t} of {T} steps. Suppose you had to answer now: what is your final answer? "
                f"Reply with a single number.")
            out.append(("user", pending + "\n\n" + q))
        else:
            raise ValueError(kind)
        return out

    def render(self, tasks: TextTasks, i: int, ep: Episode, kind: str) -> str:
        if self.style == "base":
            return self._render_base(tasks, i, ep, kind)
        turns = self.turns(tasks, i, ep, kind)
        if self.system == "merge":
            sys_text = turns[0][1]
            turns = turns[1:]
            turns[0] = (turns[0][0], sys_text + "\n\n" + turns[0][1])
        return self._chat(turns)

    def _chat(self, turns: list[tuple[str, str]]) -> str:
        tok = self.tokenizer
        if tok is not None and getattr(tok, "chat_template", None):
            msgs = [{"role": r, "content": c} for r, c in turns]
            kwargs = dict(self.chat_kwargs)
            kwargs.setdefault("enable_thinking", self.thinking)
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
            except TypeError:  # template without the enable_thinking switch
                kwargs.pop("enable_thinking", None)
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
        return "".join(f"<|{r}|>\n{c}\n" for r, c in turns) + "<|assistant|>\n"

    def _render_base(self, tasks: TextTasks, i: int, ep: Episode, kind: str) -> str:
        fam, rec, T = tasks.family, tasks.records[i], tasks.budget
        acts, _ = option_labels(tasks, i)
        parts = [fam.system_text(), "", self._intro(tasks, i), ""]
        seen: list[tuple[int, int]] = []
        for k, (a, o, shown) in enumerate(ep.steps):
            if shown:
                parts.append(f"Step {k + 1} of {T}. Action: {acts[a]}")
                seen.append((a, o))
                parts.append(self._observation(fam, rec, a, o, seen))
        if kind == "action":
            parts.append(f"Step {ep.t + 1} of {T}. Action:")
        elif kind == "answer":
            if ep.t < T:
                parts.append(f"(Asked after {ep.t} of {T} steps.)")
            parts.append("Final answer:")
        else:
            raise ValueError(kind)
        return "\n".join(parts)

    def episode_text(self, tasks: TextTasks, i: int, ep: Episode, answer: int | None) -> tuple[str, list[tuple[int, str]]]:
        """Base style only: the full append-only transcript and the character offset of every decision label.

        Returns ``(text, [(prompt_end_offset, label_text), ...])``; ``text[:offset]`` is exactly the prompt
        ``render`` produces for that decision, so training and evaluation see identical contexts.
        """
        if self.style != "base":
            raise ValueError("episode_text needs the append-only base style")
        if not all(shown for _, _, shown in ep.steps):
            raise ValueError("episode_text needs fully shown episodes (hidden steps break append-only prompts)")
        acts, ans = option_labels(tasks, i)
        marks: list[tuple[int, str, str]] = []
        for k, (a, _, _) in enumerate(ep.steps):
            marks.append((-1, self.label_text(acts[a]), self._render_base(tasks, i, Episode(ep.steps[:k]), "action")))
        prompt = self._render_base(tasks, i, ep, "answer")
        text = prompt
        if answer is not None:
            marks.append((-1, self.label_text(ans[answer]), prompt))
            text = prompt + self.label_text(ans[answer])
        out = []
        for _, lab, p in marks:
            if text[: len(p)] != p or text[len(p): len(p) + len(lab)] != lab:
                raise AssertionError("base transcript is not append-only")
            out.append((len(p), lab))
        return text, out
