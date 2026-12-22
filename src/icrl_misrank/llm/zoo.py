"""Candidates: zoo entries (configs/llm/zoo/*.yaml) and controlled-pool checkpoints (runs of ``icrl llm train``).

A *candidate* is one model the selectors rank. Its spec says how to load and prompt it::

    {name, model, revision, style, system, backend, dtype, quantization, max_model_len,
     gpu_memory_utilization, think_budget, envs, pool, size_b, org, stage, recipe, seed, checkpoint}
"""
from __future__ import annotations

from pathlib import Path

from ..utils.config import load_yaml
from ..utils.io import read_json
from .config import LEAN_ENVS, LLM_DIR


def zoo_path(name_or_path: str) -> Path:
    p = Path(name_or_path)
    return p if p.suffix in (".yaml", ".yml") and p.exists() else LLM_DIR / "zoo" / f"{name_or_path}.yaml"


def load_zoo(name_or_path: str = "lean") -> dict:
    """The zoo file plus its pinned hub revisions (``<zoo>.revisions.json``, written by ``zoo --check --pin``)."""
    path = zoo_path(name_or_path)
    zoo = load_yaml(path)
    pins = path.with_suffix(".revisions.json")
    zoo["_revisions"] = read_json(pins) if pins.exists() else {}
    return zoo


def pinned_revision(model_id: str, zoo_name: str = "lean") -> str | None:
    """The pinned hub commit of ``model_id`` (None for local paths or unpinned ids)."""
    if Path(model_id).exists():
        return None
    return load_zoo(zoo_name).get("_revisions", {}).get(model_id)


def zoo_entries(zoo: dict, section: str = "models", names: list[str] | None = None, pool: str | None = None) -> list[dict]:
    defaults = zoo.get("defaults", {})
    pins = zoo.get("_revisions", {})
    out = []
    for raw in zoo.get(section, []) or []:
        e = {**defaults, **raw}
        if not e.get("revision") and e["model"] in pins:
            e["revision"] = pins[e["model"]]
        e["pool"] = list(e.get("pool") or [])
        e.setdefault("envs", list(LEAN_ENVS))
        if names and e["name"] not in names:
            continue
        if pool and pool not in e["pool"]:
            continue
        out.append(e)
    if names:
        missing = set(names) - {e["name"] for e in out}
        if missing:
            raise KeyError(f"unknown zoo candidates {sorted(missing)}")
    return out


def find_candidate(zoo_name: str, name: str) -> dict:
    zoo = load_zoo(zoo_name)
    for section in ("models", "heldout"):
        hits = zoo_entries(zoo, section, pool=None)
        for e in hits:
            if e["name"] == name:
                return e
    raise KeyError(f"no candidate {name!r} in zoo {zoo_name!r}")


def checkpoint_candidate(run_dir: str | Path, checkpoint: float, backend: str = "vllm") -> dict:
    """Spec of a controlled-pool checkpoint saved by ``icrl llm train`` (meta.json in the run directory)."""
    run_dir = Path(run_dir)
    meta = read_json(run_dir / "meta.json")
    path = run_dir / "checkpoints" / f"ckpt_{checkpoint:.2f}"
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"checkpoint {path} missing (not trained yet, or deleted after a hub push?)")
    return {"name": f"{meta['run_name']}-c{checkpoint:.2f}", "model": str(path), "style": "base", "system": "separate",
            "backend": backend, "dtype": "bfloat16", "max_model_len": 4096, "gpu_memory_utilization": 0.40,
            "think_budget": 0, "envs": list(meta.get("envs", LEAN_ENVS)), "pool": ["e2", f"e2_s{meta['seed']}"],
            "size_b": meta.get("size_b"), "org": "controlled", "stage": meta["recipe"], "recipe": meta["recipe"],
            "seed": int(meta["seed"]), "checkpoint": float(checkpoint), "base_model": meta.get("base_model")}


def build_backend(spec: dict, backend: str | None = None, **overrides):
    """Load the candidate's backend; keyword ``overrides`` win over the spec (e.g. ``dtype``, ``device``)."""
    from .backends import make_backend

    kind = backend or spec.get("backend", "vllm")
    common = {"style": spec.get("style", "chat"), "dtype": spec.get("dtype", "bfloat16"), "revision": spec.get("revision"),
              "trust_remote_code": bool(spec.get("trust_remote_code", False))}
    if kind == "hf":
        return make_backend("hf", spec["model"], **{**common, **overrides})
    if kind == "vllm":
        common.update({"quantization": spec.get("quantization"), "max_model_len": int(spec.get("max_model_len", 4096)),
                       "gpu_memory_utilization": float(spec.get("gpu_memory_utilization", 0.85))})
        return make_backend("vllm", spec["model"], **{**common, **overrides})
    if kind == "fake":                         # dry runs: a distinct deterministic fake model per candidate name
        import zlib

        return make_backend("fake", seed=int(overrides.pop("seed", zlib.crc32(spec["name"].encode()))), **overrides)
    raise ValueError(kind)


def build_agent(spec: dict, backend, prior_hint: bool = False):
    from .agents import LLMAgent
    from .render import Renderer

    think = int(spec.get("think_budget", 0) or 0)
    renderer = Renderer(spec.get("style", "chat"), tokenizer=backend.tokenizer, system=spec.get("system", "separate"),
                        thinking=think > 0, prior_hint=prior_hint, chat_kwargs=spec.get("chat_kwargs"))
    return LLMAgent(backend, renderer, think_budget=think, name=spec["name"])


def check_hub(entries: list[dict]) -> list[dict]:
    """Does every model id (and revision) exist and is it accessible with the current HF token?"""
    from huggingface_hub import HfApi

    api = HfApi()
    rows = []
    for e in entries:
        if Path(e["model"]).exists():
            rows.append({"name": e["name"], "model": e["model"], "ok": True, "note": "local path"})
            continue
        try:
            info = api.model_info(e["model"], revision=e.get("revision"))
            gated = getattr(info, "gated", False)
            rows.append({"name": e["name"], "model": e["model"], "ok": True, "sha": getattr(info, "sha", None),
                         "note": f"gated={gated}" + (f" sha={info.sha[:8]}" if getattr(info, "sha", None) else "")})
        except Exception as err:  # noqa: BLE001 - report every failure kind
            rows.append({"name": e["name"], "model": e["model"], "ok": False, "note": f"{type(err).__name__}: {err}"[:160]})
    return rows
