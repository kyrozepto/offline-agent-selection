"""Config composition for the LLM study: base.yaml + llm/base.yaml + an environment + overrides."""
from __future__ import annotations

from pathlib import Path

from ..utils.config import load_config, load_config_file
from ..utils.platform import REPO_ROOT

CONFIG_DIR = REPO_ROOT / "configs"
LLM_DIR = CONFIG_DIR / "llm"
LLM_PROTOCOL = REPO_ROOT / "protocol" / "llm" / "protocol.yaml"
LEAN_ENVS = ("text_bandit", "clinic", "faultloc")
HELDOUT_ENVS = ("clinic_heldout",)


def resolve_llm(kind: str, name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    cand = LLM_DIR / kind / f"{name_or_path}.yaml"
    if not cand.exists():
        raise FileNotFoundError(f"No llm {kind} config named {name_or_path!r} ({cand})")
    return cand


def compose_llm(env: str, overrides: list[str] = (), extra: list[str] = ()) -> dict:
    paths = [CONFIG_DIR / "base.yaml", LLM_DIR / "base.yaml", resolve_llm("envs", env), *extra]
    return load_config(paths, overrides)


def load_recipe(name_or_path: str) -> dict:
    return load_config_file(resolve_llm("recipes", name_or_path))


def offline_lengths(cfg: dict) -> list[int]:
    T = int(cfg["family"]["generator"]["budget"])
    return sorted({max(1, int(round(f * T))) for f in cfg["llm"]["eval"]["offline_fracs"]})
