"""Agent-independent evidence collectors for the supplied-history (offline) score.

``expert`` measures every option with the right instrument. ``expert_noisy`` takes the same measurements in a shuffled
order, with ``NOISE_STEPS`` random exploration steps (actions that cannot undo a measurement) before each one, so the
evidence is complete but has to be found in a messy log, like a real agent's log. Its random stream is redrawn until the
reference reader recovers the answer (``controls.reference_reader``), so every ``expert_noisy`` history is sufficient.
The study's main histories, other agents' recorded online runs (cross-play), are produced by ``run.py``. ``partial`` and
``random`` are kept for the record: the pilot showed them at chance, so the main run no longer uses them. Every logger
writes the same step records as an online run.

A supplied history never contains a final decision: ``supplied`` cuts a record before the step that completes the task.
The scripted collectors never decide. A random or LLM logger can, and its choice would otherwise sit in the record as an
answer to copy.
"""
from __future__ import annotations

import random

from .tasks import Env

LOGGERS = ("expert", "expert_noisy")
RANDOM_STEPS = 40
NOISE_STEPS = 3
NOISY_ATTEMPTS = 5
DIRECTIONS = ("north", "east", "south", "west")
# Random exploration that cannot drop, give away, eat or pick up an object, or open a dialog, so no step undoes a measurement.
SAFE_ACTIONS = ("MOVE_DIRECTION", "ROTATE_DIRECTION", "TELEPORT_TO_LOCATION", "TELEPORT_TO_OBJECT", "USE", "READ", "OPEN", "CLOSE",
                "ACTIVATE", "DEACTIVATE", "DISCOVERY_FEED_GET_UPDATES", "DISCOVERY_FEED_GET_POST_BY_ID")


def step_record(env: Env, step: int, action: dict, result: dict) -> dict:
    ui = env.ui
    return {"step": step, "action": action, "success": result["success"], "message": result["message"],
            "extended": result["extended"], "errors": result["errors"][:2], "at": visible(ui), "done": env.card()["completed"]}


def visible(ui: dict) -> list[dict]:
    return [{"name": o["name"], "uuid": o["uuid"]} for o in ui["accessibleEnvironmentObjects"]]


def supplied(steps: list[dict]) -> list[dict]:
    """The part of a record that may be shown as a supplied history: everything before the task was completed."""
    for i, s in enumerate(steps):
        if s.get("done"):
            return steps[:i]
    return steps


def scripted(env: Env, groups: list[list[int]], instrument: int, distractors: list[int] | None = None) -> list[dict]:
    steps: list[dict] = []

    def do(action):
        steps.append(step_record(env, len(steps), action, env.act(action)))

    do({"action": "TELEPORT_TO_OBJECT", "arg1": instrument, "arg2": None})
    do({"action": "PICKUP", "arg1": instrument, "arg2": None})
    for group in groups:
        for target in group:
            do({"action": "TELEPORT_TO_OBJECT", "arg1": target, "arg2": None})
            do({"action": "USE", "arg1": instrument, "arg2": target})
    return steps


def expert(env: Env) -> list[dict]:
    p = env.plan()
    return scripted(env, p.groups, p.instrument)


def partial(env: Env, seed: int) -> list[dict]:
    """Measure about half of the options, at least one and never all, so the evidence is incomplete."""
    p = env.plan()
    r = random.Random(seed)
    n = max(1, len(p.groups) // 2)
    return scripted(env, r.sample(p.groups, n), p.instrument)


def noise_action(env: Env, r: random.Random, instrument: int) -> dict:
    """One random exploration step from ``SAFE_ACTIONS``. A random USE applies the held instrument to a random object."""
    ui = env.ui
    objs = ui["inventoryObjects"] + ui["accessibleEnvironmentObjects"]
    name = r.choice(SAFE_ACTIONS)
    action = {"action": name, "arg1": None, "arg2": None}
    if name in ("MOVE_DIRECTION", "ROTATE_DIRECTION"):
        action["arg1"] = r.choice(DIRECTIONS)
    elif name == "TELEPORT_TO_LOCATION":
        action["arg1"] = r.choice(env.teleports())
    elif name == "DISCOVERY_FEED_GET_POST_BY_ID":
        action["arg1"] = r.randint(1, 100)
    elif name == "TELEPORT_TO_OBJECT":
        near = [o["uuid"] for group in ui["nearbyObjects"]["objects"].values() for o in group]
        action["arg1"] = r.choice(near) if near else None
    elif name == "USE":
        action.update(arg1=instrument, arg2=r.choice(objs)["uuid"] if objs else None)
    elif objs:
        action["arg1"] = r.choice(objs)["uuid"]
    return action


def expert_noisy(env: Env, seed: int, n_noise: int = NOISE_STEPS) -> list[dict]:
    """The expert's measurements in a shuffled order, each after ``n_noise`` random exploration steps."""
    p = env.plan()
    r = random.Random(seed)
    steps: list[dict] = []

    def do(action):
        steps.append(step_record(env, len(steps), action, env.act(action)))

    def noise(k: int) -> None:
        for _ in range(k):
            do({"chosen_dialog_option_int": 1} if env.in_dialog() else noise_action(env, r, p.instrument))

    do({"action": "TELEPORT_TO_OBJECT", "arg1": p.instrument, "arg2": None})
    do({"action": "PICKUP", "arg1": p.instrument, "arg2": None})
    groups = [list(g) for g in p.groups]
    r.shuffle(groups)
    for group in groups:
        for target in group:
            noise(n_noise)
            do({"action": "TELEPORT_TO_OBJECT", "arg1": target, "arg2": None})
            do({"action": "USE", "arg1": p.instrument, "arg2": target})
    noise(n_noise)
    return steps


def random_policy(env: Env, seed: int, n_steps: int = RANDOM_STEPS) -> list[dict]:
    r = random.Random(seed)
    known = env.actions()
    steps: list[dict] = []
    for i in range(n_steps):
        ui = env.ui
        objs = ui["inventoryObjects"] + ui["accessibleEnvironmentObjects"]
        if env.in_dialog():
            n = max(1, len(ui["dialog_box"].get("dialogOptions", {})))
            action = {"chosen_dialog_option_int": r.randint(1, n)}
        else:
            name = r.choice(sorted(known))
            action = {"action": name, "arg1": None, "arg2": None}
            for arg in known[name]["args"]:
                if objs:
                    action[arg] = r.choice(objs)["uuid"]
            if name in ("MOVE_DIRECTION", "ROTATE_DIRECTION"):
                action["arg1"] = r.choice(DIRECTIONS)
            elif name == "TELEPORT_TO_LOCATION":
                action["arg1"] = r.choice(env.teleports())
            elif name == "DISCOVERY_FEED_GET_POST_BY_ID":
                action["arg1"] = r.randint(1, 100)
        steps.append(step_record(env, i, action, env.act(action)))
    return steps


def collect(logger: str, theme: str, seed: int, root=None, env: Env | None = None) -> dict:
    """Run one scripted logger in a fresh episode (or in ``env``, which must not have been acted in)."""
    env = env or Env(theme, seed, root)
    if logger == "expert_noisy":
        from .controls import reference_reader                 # controls imports this module

        answer = next(o.key for o in env.options() if o.correct)
        keys = [o.key for o in env.options()]
        for attempt in range(NOISY_ATTEMPTS):
            if attempt:
                env = Env(theme, seed, root)                    # a fresh episode: the last attempt changed the world
            steps = expert_noisy(env, seed * 100 + attempt)
            if reference_reader(theme, steps, keys) == answer:
                return {"logger": logger, "theme": theme, "seed": seed, "steps": steps, "card": env.card(), "attempt": attempt}
        raise RuntimeError(f"expert_noisy: no sufficient history for {theme} seed {seed} in {NOISY_ATTEMPTS} attempts")
    if logger == "expert":
        steps = expert(env)
    elif logger == "partial":
        steps = partial(env, seed)
    elif logger == "random":
        steps = random_policy(env, seed)
    else:
        raise KeyError(logger)
    return {"logger": logger, "theme": theme, "seed": seed, "steps": steps, "card": env.card()}
