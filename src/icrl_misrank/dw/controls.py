"""Controls for the two instruments of the DiscoveryWorld study. No model is involved.

``reference_reader`` reads a record with one fixed rule per theme and returns the option that the measurements identify,
or None when they identify none. It is the positive control of the offline score: on an expert history it must recover
the answer for every task. Applied to any other record, including an agent's own online run, it says whether the
collected evidence identifies the answer.

``solve`` is the positive control of the online score: scripted collection followed by the correct decision must reach
task success through this harness on every task of the manifest.

The rules, written for the Easy scenarios as they are at the pinned commit:

- Proteomics: every species measured; the outlier is the species whose nearest neighbour is farthest.
- Archaeology Dating: every artifact dated; the answer is the single largest age.
- Space Sick: the mushroom for which some instrument reports contamination. Elimination is not accepted, because four of
  the five instruments report every mushroom as normal.
- Plant Nutrients: the only nutrient found in two different plots. The scenario puts the needed nutrient, and plants,
  in two of the six pilot plots and one other nutrient in each of the remaining four.
"""
from __future__ import annotations

import math
import re

from .loggers import step_record, supplied
from .tasks import Env, Plan

NUMBER = r"[-+]?\d+(?:\.\d+)?"


def readings(steps: list[dict]):
    """(instrument uuid, target uuid, text) of every successful USE step before the task was completed."""
    for s in supplied(steps):
        a = s.get("action") or {}
        if a.get("action") == "USE" and s.get("success") and not s.get("invalid"):
            yield a.get("arg1"), a.get("arg2"), (s.get("extended") or s.get("message") or "")


def _uuid(key: str) -> str:
    return key.rsplit("uuid ", 1)[-1].strip()


def _unique_top(scores: dict) -> str | None:
    if not scores:
        return None
    top = max(scores.values())
    best = [k for k, v in scores.items() if v == top]
    return best[0] if len(best) == 1 else None


def reference_reader(theme: str, steps: list[dict], options: list[str]) -> str | None:
    """The option key that the record's measurements identify, or None."""
    if theme == "Proteomics":
        points: dict[str, tuple] = {}
        for _, _, text in readings(steps):
            m = re.search(r"investigate the (.+?)\.", text)
            values = re.findall(rf"Protein (\w+): ({NUMBER})", text)
            if m and values and m.group(1) in options:
                points[m.group(1)] = tuple(float(v) for _, v in sorted(values))
        if set(points) != set(options) or len(points) < 3 or len({len(p) for p in points.values()}) != 1:
            return None
        return _unique_top({a: min(math.dist(points[a], points[b]) for b in points if b != a) for a in points})
    if theme == "Archaeology Dating":
        by_uuid = {_uuid(k): k for k in options}
        ages: dict[str, float] = {}
        for _, target, text in readings(steps):
            m = re.search(rf"age of ({NUMBER}) years", text)
            if m and str(target) in by_uuid:
                ages[by_uuid[str(target)]] = float(m.group(1))
        return _unique_top(ages) if set(ages) == set(options) else None
    if theme == "Space Sick":
        by_uuid = {_uuid(k): k for k in options}
        hits = {by_uuid[str(target)] for _, target, text in readings(steps) if "contaminated" in text and str(target) in by_uuid}
        return next(iter(hits)) if len(hits) == 1 else None
    if theme == "Plant Nutrients":
        plots: dict[str, set] = {k: set() for k in options}
        for _, target, text in readings(steps):
            for nutrient, level in re.findall(r"- (\w+): (\w+)", text):
                if nutrient in plots and level != "zero":
                    plots[nutrient].add(target)
        counts = {k: len(v) for k, v in plots.items() if len(v) >= 2}
        return _unique_top(counts)
    raise KeyError(theme)


def coverage(steps: list[dict], plan: Plan) -> float:
    """Share of the task's options that the record measures with the task's instrument."""
    seen = {target for instrument, target, _ in readings(steps) if instrument == plan.instrument}
    return sum(any(t in seen for t in g) for g in plan.groups) / len(plan.groups)


def solve(env: Env) -> list[dict]:
    """Reference solution: measure every option, then make the correct decision. Returns the step records."""
    info, p = env.info, env.plan()
    steps: list[dict] = []

    def do(action: dict) -> None:
        steps.append(step_record(env, len(steps), action, env.act(action)))

    def go(name: str, arg1, arg2=None) -> None:
        do({"action": name, "arg1": arg1, "arg2": arg2})

    go("TELEPORT_TO_OBJECT", p.instrument)
    go("PICKUP", p.instrument)
    for target in p.targets:
        go("TELEPORT_TO_OBJECT", target)
        go("USE", p.instrument, target)
    if env.theme in ("Proteomics", "Archaeology Dating"):
        flag = info["flag"].uuid
        go("TELEPORT_TO_OBJECT", flag)
        go("PICKUP", flag)
        if env.theme == "Proteomics":                    # the scorer wants the flag one square west of the statue
            anchor = info["correctStatue"]
            x, y = anchor.getWorldLocation()
            square = (x - 1, y)
        else:                                            # and one square east of the artifact
            anchor = info["targetArtifact"]
            x, y = anchor.getWorldLocation()
            square = (x + 1, y)
        go("TELEPORT_TO_OBJECT", anchor.uuid)
        if (env.ui["agentLocation"]["x"], env.ui["agentLocation"]["y"]) != square:
            named = [k for k, v in env.api.listTeleportLocationsDict().items() if (v["gridX"], v["gridY"]) == square]
            if named:
                go("TELEPORT_TO_LOCATION", named[0])
        go("DROP", flag)
    elif env.theme == "Space Sick":
        mushroom, jar = info["objectToMove"].uuid, info["destinationContainer"].uuid
        go("TELEPORT_TO_OBJECT", mushroom)
        go("PICKUP", mushroom)
        go("TELEPORT_TO_OBJECT", jar)
        go("PUT", mushroom, jar)
    elif env.theme == "Plant Nutrients":
        controller = info["soilController"].uuid
        go("TELEPORT_TO_OBJECT", controller)
        go("TALK", controller)
        choices = env.ui["dialog_box"].get("dialogOptions", {})
        pick = [k for k, v in choices.items() if str(v).lower() == info["positiveNutrient"].lower()]
        if pick:
            do({"chosen_dialog_option_int": int(pick[0])})
    else:
        raise KeyError(env.theme)
    return steps


__all__ = ["reference_reader", "coverage", "solve", "readings"]
