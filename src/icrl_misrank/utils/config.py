"""YAML configuration loading with ``_base_`` composition and dotted overrides.

Every run is described by a single resolved dictionary built from:

1. ``configs/base.yaml`` (tracking, paths, device defaults),
2. a family file (task generator, splits, protocols),
3. a method file (model, training schedule),
4. command-line overrides such as ``train.steps=2000`` or ``seed=3``.

A config file may list parent files under ``_base_`` (paths relative to the
file). Parents are merged first, then the file itself. Dicts merge
recursively; lists and scalars are replaced.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level")
    return data


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: ``override`` merged into ``base`` recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config_file(path: str | Path) -> dict:
    """Load one YAML file, resolving its ``_base_`` parents recursively."""
    path = Path(path)
    raw = load_yaml(path)
    bases = raw.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        merged = deep_merge(merged, load_config_file((path.parent / base).resolve()))
    return deep_merge(merged, raw)


def parse_override(text: str) -> tuple[list[str], Any]:
    if "=" not in text:
        raise ValueError(f"Override must look like key.sub=value, got {text!r}")
    key, value = text.split("=", 1)
    return key.strip().split("."), yaml.safe_load(value)


def set_by_path(cfg: dict, keys: list[str], value: Any) -> None:
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


def cfg_get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def load_config(paths: Iterable[str | Path], overrides: Iterable[str] = ()) -> dict:
    cfg: dict = {}
    for path in paths:
        if path:
            cfg = deep_merge(cfg, load_config_file(path))
    for text in overrides:
        keys, value = parse_override(text)
        set_by_path(cfg, keys, value)
    return cfg


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: Any, length: int = 10) -> str:
    """Short stable hash of any JSON-serialisable config fragment."""
    return hashlib.sha256(canonical_json(cfg).encode()).hexdigest()[:length]


def dump_yaml(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
