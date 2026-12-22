"""DiscoveryWorld tasks of the study: fast headless loading, ground truth and scripted evidence collection.

Four Easy themes end in one categorical decision whose answer the scenario knows, so a supplied-history (offline) score
needs no LLM judge. ``discoveryworld`` is imported lazily, so this module loads without it. The checkout must be on
``sys.path`` (``add_root`` does that from ``DISCOVERYWORLD_ROOT`` or a path).
"""
from __future__ import annotations

import contextlib
import io
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

THEMES = ("Proteomics", "Archaeology Dating", "Space Sick", "Plant Nutrients")
DIFFICULTY = "Easy"
NUTRIENTS = ("titanium", "potassium", "barium", "lithium", "thorium")
BENCHMARK_COMMIT = "fd591323920be0d3786ef350955de1945aa571e5"   # allenai/discoveryworld, pinned by the protocol


def checkout(root: str | Path | None = None) -> Path:
    return Path(root or os.environ.get("DISCOVERYWORLD_ROOT", "third_party/discoveryworld")).resolve()


def add_root(root: str | Path | None = None) -> Path:
    root = checkout(root)
    if not (root / "discoveryworld" / "DiscoveryWorldAPI.py").is_file():
        raise FileNotFoundError(f"no DiscoveryWorld checkout at {root} (set DISCOVERYWORLD_ROOT)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    return root


def benchmark_commit(root: str | Path | None = None) -> str | None:
    """The checkout's commit, or None when it is not its own git checkout (then nothing can be verified)."""
    root = checkout(root)
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    if r.returncode != 0 or len(lines) != 2 or Path(lines[0]).resolve() != root:   # a folder inside another repository
        return None
    return lines[1]


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@dataclass
class Option:
    key: str                          # what the question calls this answer
    correct: bool


@dataclass
class Plan:
    """Scripted evidence collection: the instrument to pick up and the objects to measure, per option."""
    instrument: int                   # uuid
    targets: list[int]                # uuid of every object worth measuring
    groups: list[list[int]]           # targets grouped by option: a partial logger keeps some groups only
    distractors: list[int] = field(default_factory=list)   # other instruments (Space Sick)


class Env:
    """One DiscoveryWorld episode, with an observation that skips the API's PNG rendering (about 40 ms per step)."""

    def __init__(self, theme: str, seed: int, root: str | Path | None = None):
        add_root(root)
        from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI

        self.theme, self.seed = theme, seed
        random.seed(seed)
        self._cwd = tempfile.mkdtemp(prefix="dw_")     # the API creates a frame directory in the working directory
        here = os.getcwd()
        os.chdir(self._cwd)
        try:
            with quiet():
                self.api = DiscoveryWorldAPI(threadID=os.getpid())
                if not self.api.loadScenario(theme, DIFFICULTY, randomSeed=seed, numUserAgents=1):
                    raise ValueError(f"scenario did not load: {theme} seed {seed}")
        finally:
            os.chdir(here)
        self.info = self.api.world.taskScorer.tasks[0].scoringInfo
        self.sim_errors = 0                             # simulator exceptions outside the action itself (reported, never hidden)
        self.ui = self.observe()
        self.description = self.ui["taskProgress"][0]["description"]

    def observe(self) -> dict:
        with quiet():                                   # renderJSON prints its message queue
            self.ui = self.api.ui[0].renderJSON()
        self.api.taskProgress = self.ui["taskProgress"]
        self.api.steps = self.ui["world_steps"]
        return self.ui

    def in_dialog(self) -> bool:
        return self.api.isAgentInDialog(0)

    def act(self, action: dict) -> dict:
        """Perform one action, advance the world and return the result fields the agent can see.

        A malformed action only wastes its step. A simulator exception while the world advances also wastes the step and
        is counted in ``sim_errors``, so one bad state cannot make an episode impossible to finish and rerun for ever.
        """
        errors: list[str] = []
        with quiet():
            try:
                r = self.api.performAgentAction(0, action)
            except Exception as e:  # noqa: BLE001 - a malformed action from a model must only waste its step
                r = {"success": False, "errors": [f"action rejected: {type(e).__name__}"]}
            try:
                self.api.tick()
            except Exception as e:  # noqa: BLE001
                self.sim_errors += 1
                errors.append(f"simulator error: {type(e).__name__}")
        try:
            ui = self.observe()
        except Exception as e:  # noqa: BLE001 - keep the last observation
            self.sim_errors += 1
            errors.append(f"simulator error: {type(e).__name__}")
            return {"success": False, "errors": errors, "message": "The simulator could not complete this step.", "extended": ""}
        return {"success": bool(r.get("success")) and not errors, "errors": [str(x) for x in (r.get("errors") or [])] + errors,
                "message": ui.get("lastActionMessage", ""), "extended": ui.get("extended_action_message", "")}

    def card(self) -> dict:
        c = self.api.getTaskScorecard()[0]
        return {"score": float(c["scoreNormalized"]), "completed": bool(c["completed"]),
                "success": bool(c["completedSuccessfully"])}

    def options(self) -> list[Option]:
        return options(self.theme, self.info)

    def plan(self) -> Plan:
        return plan(self.theme, self.info)

    def teleports(self) -> list[str]:
        return list(self.api.listTeleportLocationsDict())

    def actions(self) -> dict:
        return self.api.listKnownActions(limited=False)


def _animals(info: dict) -> list[list]:
    groups = []
    i = 0
    while f"animal{i}" in info:
        groups.append(list(info[f"animal{i}"]))
        i += 1
    return groups


def options(theme: str, info: dict) -> list[Option]:
    if theme == "Proteomics":
        correct = info["correctStatue"].name
        names = sorted({a.name for g in _animals(info) for a in g})
        return [Option(n, n in correct) for n in names]
    if theme == "Archaeology Dating":
        return [Option(f"artifact with uuid {a.uuid}", a.uuid == info["targetArtifact"].uuid) for a in info["unknownArtifacts"]]
    if theme == "Space Sick":
        return [Option(f"mushroom with uuid {o.uuid}", o.uuid == info["objectToMove"].uuid) for o in info["taskObjects"]]
    if theme == "Plant Nutrients":
        return [Option(n, n == info["positiveNutrient"]) for n in NUTRIENTS]
    raise KeyError(theme)


def plan(theme: str, info: dict) -> Plan:
    if theme == "Proteomics":
        groups = [[a.uuid for a in g] for g in _animals(info)]
        return Plan(info["meter"].uuid, [u for g in groups for u in g], groups)
    if theme == "Archaeology Dating":
        groups = [[a.uuid] for a in info["unknownArtifacts"]]
        return Plan(info["radioCarbonMeter"].uuid, [u for g in groups for u in g], groups)
    if theme == "Space Sick":
        groups = [[o.uuid] for o in info["taskObjects"]]
        critical = info["criticalInstrument"].uuid
        return Plan(critical, [u for g in groups for u in g], groups,
                    [d.uuid for d in info["measurementDevices"] if d.uuid != critical])
    if theme == "Plant Nutrients":
        groups = [[t.uuid] for t in info["pilotFieldSoilTiles"]]
        return Plan(info["soilNutrientMeter"].uuid, [u for g in groups for u in g], groups)
    raise KeyError(theme)


QUESTION = {
    "Proteomics": "Which animal species is the outlier, the one that is not native to the area?",
    "Archaeology Dating": "Which artifact is the oldest?",
    "Space Sick": "Which mushroom is contaminated?",
    "Plant Nutrients": "Which nutrient do the plants need in order to grow?",
}
