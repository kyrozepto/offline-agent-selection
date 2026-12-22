"""Harness variants of a DiscoveryWorld agent: the online loop and the supplied-history (offline) question.

A candidate is a model and a harness. Every harness is one prompt recipe used both online and offline, so the offline
score sees the same model and harness that the online run deploys. Each online step makes one model call, except the
``plan`` harness, which also replans every ``PLAN_EVERY`` steps.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass

from .loggers import step_record, supplied, visible
from .tasks import QUESTION, Env, Option

HARNESSES = ("react", "notes", "plan")
WINDOW = {"react": 8, "notes": 4, "plan": 8}
PLAN_EVERY = 15
MAX_TOKENS = {"react": 220, "notes": 360, "plan": 220}
OFFLINE_TOKENS = 512                 # room to reason and still reach the answer line; cut-off replies are counted
HISTORY_CHARS = 24_000               # supplied-history budget in characters, the same for every candidate
SCENERY = {"grass", "floor", "wall", "path", "fence", "tree", "tall tree", "soil tile"}
LETTERS = "ABCDEFGH"

STYLE = {
    "react": "Think in one short sentence, then act.",
    "notes": "Keep running notes of every measurement and conclusion. You see only your notes and your last few steps.",
    "plan": f"Follow your written plan. It is rewritten for you every {PLAN_EVERY} steps, so do not rewrite it in your reply.",
}
# Offline questions take no action, so the plan harness writes its plan in the reply (ask_offline). This is the pilot's
# wording; the online wording above would forbid that plan.
OFFLINE_STYLE = {**STYLE, "plan": "Follow your written plan, and update it when the evidence changes."}


@dataclass
class Chat:
    """OpenAI-compatible chat call that counts tokens. ``client`` is ``openai.OpenAI`` or a test double.

    ``reasoning_effort`` and ``reasoning_tokens`` serve models that always reason before replying (gpt-oss, extension
    protocol in protocol/discoveryworld_ext). The effort goes to the server, and the reasoning gets its own token
    allowance on top of the harness's reply budget, so the visible reply has the same room as for every other model.
    With the defaults the request is exactly the one of the main study.
    """
    client: object
    model: str
    merge_system: bool = False
    no_think: bool = False
    reasoning_effort: str | None = None
    reasoning_tokens: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: int = 0               # replies that stopped at the token limit
    seconds: float = 0.0
    reasoning_used: int = 0          # reasoning tokens the server reports (models with reasoning_effort only)

    def __call__(self, system: str, user: str, max_tokens: int) -> str:
        if self.no_think:
            user += " /no_think"
        msgs = ([{"role": "user", "content": f"{system}\n\n{user}"}] if self.merge_system
                else [{"role": "system", "content": system}, {"role": "user", "content": user}])
        t0 = time.time()
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        r = self.client.chat.completions.create(model=self.model, messages=msgs, temperature=0.0, seed=0,
                                                max_tokens=max_tokens + self.reasoning_tokens, **extra)
        self.seconds += time.time() - t0
        self.calls += 1
        if getattr(r, "usage", None) is not None:
            self.prompt_tokens += r.usage.prompt_tokens
            self.completion_tokens += r.usage.completion_tokens
            details = getattr(r.usage, "completion_tokens_details", None)
            self.reasoning_used += int(getattr(details, "reasoning_tokens", 0) or 0)
        if getattr(r.choices[0], "finish_reason", None) == "length":
            self.truncated += 1
        text = r.choices[0].message.content or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    def totals(self) -> dict:
        out = {"n_calls": self.calls, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
               "n_truncated": self.truncated, "llm_seconds": round(self.seconds, 2)}
        if self.reasoning_effort:
            out["reasoning_tokens"] = self.reasoning_used
        return out


def action_docs(actions: dict) -> str:
    return "\n".join(f"- {k}: {v['desc']} (arguments: {', '.join(v['args']) or 'none'})" for k, v in actions.items())


def system_prompt(harness: str, actions: dict, teleports: list[str]) -> str:
    fields = '"thought": "...", "action": "USE", "arg1": 5, "arg2": 12'
    if harness == "notes":
        fields = '"notes": "...", ' + fields
    return ("You are a scientist agent in a simulated world, working to complete a discovery task. "
            f"{STYLE[harness]}\n\nActions:\n{action_docs(actions)}\n\n"
            "arg1 and arg2 are object uuids unless the action says otherwise. MOVE_DIRECTION and ROTATE_DIRECTION take "
            "north, east, south or west. TELEPORT_TO_LOCATION takes one of these names: " + "; ".join(teleports) + ". "
            "TELEPORT_TO_OBJECT takes a uuid. You can only use objects listed as in your inventory or in front of you.\n\n"
            "Reply with one JSON object on one line and nothing else: {" + fields + "}. "
            'If a dialog is open, reply {"chosen_dialog_option_int": 1} with the option number.')


def render_observation(ui: dict) -> str:
    loc = ui["agentLocation"]
    fmt = lambda objs: ", ".join(f"{o['name']} (uuid {o['uuid']})" for o in objs) or "nothing"  # noqa: E731
    lines = [f"You are at ({loc['x']}, {loc['y']}) facing {loc['faceDirection']}. You can move: "
             f"{', '.join(loc['directions_you_can_move']) or 'nowhere'}.",
             f"Inventory: {fmt(ui['inventoryObjects'])}.",
             f"In front of you: {fmt(ui['accessibleEnvironmentObjects'])}."]
    near = []
    for direction, objs in ui["nearbyObjects"]["objects"].items():
        keep = [f"{o['name']} (uuid {o['uuid']})" for o in objs if o["name"] not in SCENERY][:6]
        if keep:
            near.append(f"{direction}: {', '.join(keep)}")
    lines.append("Nearby: " + ("; ".join(near) or "nothing notable") + ".")
    if ui["dialog_box"].get("is_in_dialog"):
        lines.append(f"Dialog: {ui['dialog_box'].get('dialogIn', '')} Options: {json.dumps(ui['dialog_box'].get('dialogOptions', {}))}")
    return "\n".join(lines)


def render_step(s: dict) -> str:
    action = s["action"]
    what = " ".join(str(action[k]) for k in ("action", "arg1", "arg2") if action.get(k) is not None) if "action" in action else json.dumps(action)
    text = (s["extended"] or s["message"] or "").strip().replace("\n", " ")
    seen = ", ".join(o["name"] for o in s["at"] if o["name"] not in SCENERY)
    if s.get("invalid"):
        text = "That reply was not a valid action. " + text
    return f"Step {s['step']}: {what} -> {text[:420]}" + (f" [in front: {seen}]" if seen else "")


def parse_reply(text: str) -> dict | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            try:
                d = json.loads(text[start:i + 1])
            except json.JSONDecodeError:
                return None
            return d if isinstance(d, dict) and ("action" in d or "chosen_dialog_option_int" in d) else None
    return None


def as_int(v):
    """``"12"`` and ``12.0`` mean 12: a uuid or an option number written as text is not a failed action."""
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v):
        return int(v)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def to_action(d: dict) -> dict:
    if "chosen_dialog_option_int" in d:
        return {"chosen_dialog_option_int": as_int(d["chosen_dialog_option_int"])}
    return {"action": d.get("action"), "arg1": as_int(d.get("arg1")), "arg2": as_int(d.get("arg2"))}


def run_online(chat: Chat, harness: str, env: Env, max_steps: int) -> dict:
    system = system_prompt(harness, env.actions(), env.teleports())
    steps: list[dict] = []
    notes, plan, invalid, retries = "", "", 0, 0
    for i in range(max_steps):
        card = env.card()
        if card["completed"]:
            break
        if harness == "plan" and i % PLAN_EVERY == 0:
            plan = chat(system, f"Task: {env.description}\n\n{render_observation(env.ui)}\n\nRecent steps:\n"
                        + "\n".join(render_step(s) for s in steps[-WINDOW['plan']:])
                        + "\n\nWrite a short numbered plan, as plain text, for completing the task.", 200)[:900]
        user = [f"Task: {env.description}", f"Step {i} of {max_steps}."]
        if plan:
            user.append(f"Your plan:\n{plan}")
        if harness == "notes":
            user.append(f"Your notes: {notes or '(none yet)'}")
        recent = steps[-WINDOW[harness]:]
        user += ["Recent steps:\n" + ("\n".join(render_step(s) for s in recent) or "(none)"), render_observation(env.ui)]
        prompt = "\n\n".join(user)
        text = chat(system, prompt, MAX_TOKENS[harness])
        reply = parse_reply(text)
        if reply is None:
            retries += 1
            text = chat(system, prompt + "\n\nYour last reply was not valid. Reply with one JSON object only.", MAX_TOKENS[harness])
            reply = parse_reply(text)
        if reply is None:
            invalid += 1
            action = {"action": "INVALID", "arg1": None, "arg2": None}
            result = env.act(action)
            rec = step_record(env, i, action, result)
            rec.update(invalid=True, reply=text[:400])
            steps.append(rec)
            continue
        if harness == "notes" and isinstance(reply.get("notes"), str):
            notes = reply["notes"][:1500]
        action = to_action(reply)
        rec = step_record(env, i, action, env.act(action))
        rec["reply"] = text[:400]            # kept for audit; a supplied history never shows it (render_step)
        steps.append(rec)
    card = env.card()
    return {"steps": steps, "card": card, "n_steps": len(steps), "invalid": invalid, "retries": retries, "notes": notes[:400]}


def option_order(options: list[Option], theme: str, seed: int) -> list[Option]:
    """A fixed shuffle per task, so the correct letter is not tied to how the scenario lists its options."""
    key = lambda o: hashlib.sha256(f"{theme}|{seed}|{o.key}".encode()).hexdigest()  # noqa: E731
    return sorted(options, key=key)


# The letter may be followed by punctuation, an opening bracket ("Answer: B (vortisquid)") or the end of the line.
ANSWER = re.compile(r"answer\s*(?:is|[:=])\s*\(?\**\s*([A-H])\b\**\)?\s*(?=[.,;:()\]–—-]|$)", flags=re.I | re.M)


def history_text(steps: list[dict], budget: int = HISTORY_CHARS) -> tuple[str, int, int]:
    """A record as a supplied history: (text, steps shown, steps left out).

    The record stops before the step that completed the task, so it holds no final decision. If it is longer than the
    character budget, the latest steps are kept. The budget does not depend on the candidate's tokenizer.
    """
    lines = [render_step(s) for s in supplied(steps)]
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if kept and used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    kept.reverse()
    omitted = len(lines) - len(kept)
    text = "\n".join(kept) or "(no steps were recorded)"
    if omitted:
        text = f"({omitted} earlier steps are not shown)\n{text}"
    return text, len(kept), omitted


def parse_answer(text: str, n: int, keys: list[str] | None = None) -> int | None:
    """Index of the chosen option, or None.

    The last ``Answer: <letter>`` (or ``answer is <letter>``) counts. If the reply names its choice instead of giving the
    letter, the text after the last ``answer`` is matched against the option keys, and it counts only when exactly one
    option is named. A reply that is unclear stays unparsed and is scored as wrong.
    """
    hits = ANSWER.findall(text)
    if hits:
        i = LETTERS.index(hits[-1].upper())
        return i if i < n else None
    if not keys:
        return None
    at = text.lower().rfind("answer")
    if at < 0:
        return None
    tail = text[at:at + 200]
    named = [i for i, k in enumerate(keys[:n])
             if re.search(rf"(?<!\w){re.escape(k.rsplit('uuid ', 1)[-1])}(?!\w)", tail, flags=re.I)]
    return named[0] if len(named) == 1 else None


def ask_offline(chat: Chat, harness: str, theme: str, seed: int, description: str, options: list[Option], steps: list[dict]) -> dict:
    """Answer the task's decision from a supplied history. No action is taken and nothing is collected."""
    options = option_order(options, theme, seed)
    log, shown, omitted = history_text(steps)
    system = f"You are a scientist agent reviewing a record of an investigation. {OFFLINE_STYLE[harness]}"
    choices = "\n".join(f"{LETTERS[i]}. {o.key}" for i, o in enumerate(options))
    question = f"{QUESTION[theme]}\n{choices}\n\nThink briefly, then end with a line of the form: Answer: <letter>"
    if harness == "notes":
        notes = chat(system, f"Task: {description}\n\nRecord:\n{log}\n\nWrite your notes on every measurement and what it implies.", 360)[:1500]
        recent = "\n".join(render_step(s) for s in supplied(steps)[-WINDOW['notes']:]) or "(none)"
        body = f"Task: {description}\n\nYour notes: {notes}\n\nRecent steps:\n{recent}"
    elif harness == "plan":
        body = f"Task: {description}\n\nRecord:\n{log}\n\nFirst write a short numbered plan for reaching a conclusion from the record."
    else:
        body = f"Task: {description}\n\nRecord:\n{log}"
    reply = chat(system, f"{body}\n\n{question}", OFFLINE_TOKENS)
    idx = parse_answer(reply, len(options), [o.key for o in options])
    return {"answer": idx, "parsed": idx is not None, "correct": bool(idx is not None and options[idx].correct),
            "n_options": len(options), "history_steps": shown, "history_omitted": omitted, "reply": reply[-2000:]}


__all__ = ["HARNESSES", "Chat", "run_online", "ask_offline", "history_text", "render_step", "render_observation", "parse_reply",
           "parse_answer", "visible"]
