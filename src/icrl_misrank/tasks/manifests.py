"""Load the original tasks and verify their configuration and content."""
from pathlib import Path

from .. import GENERATOR_VERSION
from ..envs import make_family
from ..utils.hashing import sha256_json, sha256_text_file
from ..utils.io import read_json, read_jsonl
from ..utils.platform import REPO_ROOT


def split_cfg(family_cfg: dict, split: str) -> dict:
    splits = family_cfg.get("splits") or {}
    if split not in splits:
        raise KeyError(f"Split {split!r} not defined for family {family_cfg['name']!r}; have {list(splits)}")
    return splits[split]


def generator_signature(family_cfg: dict) -> dict:
    return {
        "kind": family_cfg["kind"],
        "name": family_cfg["name"],
        "seed_namespace": family_cfg.get("seed_namespace", family_cfg["name"]),
        "generator": family_cfg.get("generator", {}),
        "generator_version": GENERATOR_VERSION,
    }


def _split_signature(family_cfg: dict, split: str) -> dict:
    return {**generator_signature(family_cfg), "split": split, "split_cfg": split_cfg(family_cfg, split)}


def manifest_dir(family_cfg: dict) -> Path:
    return REPO_ROOT / "manifests" / family_cfg["name"]


def _index_path(family_cfg: dict) -> Path:
    return manifest_dir(family_cfg) / "index.json"


def load_split(family_cfg: dict, split: str) -> list[dict]:
    """Load a manifest, verifying its hash and that it matches the current config."""
    path = manifest_dir(family_cfg) / f"{split}.jsonl"
    index_path = _index_path(family_cfg)
    index = read_json(index_path) if index_path.exists() else {"splits": {}}
    entry = index.get("splits", {}).get(split)
    sig_hash = sha256_json(_split_signature(family_cfg, split))
    if entry is None or entry["signature_sha256"] != sig_hash:
        raise RuntimeError(f"Missing or incompatible manifest entry for {path}")
    if sha256_text_file(path) != entry["sha256"]:
        raise RuntimeError(f"Manifest {path} does not match its recorded hash (edited by hand?)")
    return read_jsonl(path)


def load_tasks(family_cfg: dict, split: str, limit: int | None = None):
    records = load_split(family_cfg, split)
    if limit is not None:
        records = records[:limit]
    return make_family(family_cfg).tasks_from_records(records)
