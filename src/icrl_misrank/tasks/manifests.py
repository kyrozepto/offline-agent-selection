"""Split manifests.

A manifest is a JSONL file listing every task in a split with its public
seed and resolved parameters, e.g. for the bandit family::

    {"task_id": "bandit/test_q50/00007", "task_seed": 4127..., "q": 0.5,
     "b": 0.47, "regime": 1, "perm": [1, 0], "means": [0.67, 0.47], "roles": [1, 0]}

Design rules from the outline:

- task seeds are derived from ``(seed_namespace, split, index)``, so splits
  are disjoint by construction and variants of a family that share a
  namespace (e.g. the gap-0.10 robustness family) get *paired* tasks;
- evaluation splits are stratified: exactly ``round(q * n)`` rare tasks;
  training splits draw regimes i.i.d. Bernoulli(q);
- each manifest is hashed; ``index.json`` records hashes and the generator
  signature, and loading fails loudly if the config drifted;
- final test splits are locked after the pilot (``LOCK.json``); evaluating a
  final split requires the lock and an unchanged protocol file.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import GENERATOR_VERSION
from ..envs import make_family
from ..utils.hashing import sha256_json, sha256_text_file
from ..utils.io import read_json, read_jsonl, write_json, write_jsonl
from ..utils.platform import REPO_ROOT, git_commit, manifests_root
from ..utils.seeding import rng_from_keys, seed_from_keys

DEFAULT_PROTOCOL = REPO_ROOT / "protocol" / "protocol.yaml"


def split_names(family_cfg: dict) -> list[str]:
    return list((family_cfg.get("splits") or {}).keys())


def split_cfg(family_cfg: dict, split: str) -> dict:
    splits = family_cfg.get("splits") or {}
    if split not in splits:
        raise KeyError(f"Split {split!r} not defined for family {family_cfg['name']!r}; have {list(splits)}")
    return splits[split]


def is_final_split(family_cfg: dict, split: str) -> bool:
    return bool(split_cfg(family_cfg, split).get("final", False))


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


def build_split_records(family_cfg: dict, split: str) -> list[dict]:
    family = make_family(family_cfg)
    scfg = split_cfg(family_cfg, split)
    n = int(scfg["n"])
    ns = family_cfg.get("seed_namespace", family_cfg["name"])
    q = scfg.get("q")
    if family.has_regimes:
        rng = rng_from_keys(ns, split, "regimes")
        stratified = scfg.get("stratified", not split.startswith("train"))
        if stratified:
            n_rare = int(round(float(q) * n))
            regimes = np.array([1] * n_rare + [0] * (n - n_rare))
            rng.shuffle(regimes)
        else:
            regimes = (rng.random(n) < float(q)).astype(int)
    else:
        regimes = -np.ones(n, dtype=int)

    records = []
    for i in range(n):
        seed = seed_from_keys(ns, split, i)
        if getattr(family, "anchor", False):
            params = family.task_params(seed, int(regimes[i]), pool=scfg.get("pool", "train"))
        else:
            params = family.task_params(seed, int(regimes[i]))
        records.append({"task_id": f"{family_cfg['name']}/{split}/{i:05d}", "index": i,
                        "task_seed": int(seed), "split": split, "q": q, **params})
    return records


def manifest_dir(family_cfg: dict) -> Path:
    return manifests_root() / family_cfg["name"]


def _index_path(family_cfg: dict) -> Path:
    return manifest_dir(family_cfg) / "index.json"


def write_manifests(family_cfg: dict, splits: list[str] | None = None, force: bool = False) -> dict:
    """Generate (or verify) manifest files for the requested splits."""
    out_dir = manifest_dir(family_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = _index_path(family_cfg)
    index = read_json(index_path) if index_path.exists() else {"splits": {}}
    lock = _read_lock(family_cfg)
    for split in splits or split_names(family_cfg):
        path = out_dir / f"{split}.jsonl"
        sig = _split_signature(family_cfg, split)
        entry = index["splits"].get(split)
        if path.exists() and entry and entry.get("signature_sha256") == sha256_json(sig) and not force:
            continue
        if lock and split in lock.get("splits", {}) and (path.exists() or force):
            raise RuntimeError(f"Refusing to regenerate locked final split {split!r} of {family_cfg['name']}")
        records = build_split_records(family_cfg, split)
        write_jsonl(records, path)
        # Large training manifests are not committed (only their hash is): a regenerated file
        # must reproduce the recorded hash exactly, otherwise the generator has drifted.
        if entry and entry.get("signature_sha256") == sha256_json(sig) and not force:
            if sha256_text_file(path) != entry["sha256"]:
                raise RuntimeError(f"Regenerated {path} does not match its recorded hash - the task "
                                   f"generator changed. Investigate before training.")
            continue
        regimes = [r["regime"] for r in records]
        index["splits"][split] = {
            "file": path.name,
            "sha256": sha256_text_file(path),
            "signature_sha256": sha256_json(sig),
            "n": len(records),
            "q": split_cfg(family_cfg, split).get("q"),
            "n_rare": int(sum(1 for r in regimes if r == 1)),
            "final": is_final_split(family_cfg, split),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    index["generator_signature"] = generator_signature(family_cfg)
    write_json(index, index_path)
    return index


def load_split(family_cfg: dict, split: str, auto_create: bool = True) -> list[dict]:
    """Load a manifest, verifying its hash and that it matches the current config."""
    path = manifest_dir(family_cfg) / f"{split}.jsonl"
    index_path = _index_path(family_cfg)
    index = read_json(index_path) if index_path.exists() else {"splits": {}}
    entry = index.get("splits", {}).get(split)
    sig_hash = sha256_json(_split_signature(family_cfg, split))
    if not path.exists() or entry is None:
        if not auto_create:
            raise FileNotFoundError(f"Manifest {path} missing; run `icrl manifests`")
        write_manifests(family_cfg, [split])
        index = read_json(index_path)
        entry = index["splits"][split]
    if entry["signature_sha256"] != sig_hash:
        raise RuntimeError(
            f"Manifest {path} was generated with a different generator/split config than the "
            f"current one. Regenerate with `icrl manifests --family ... --force` (this changes tasks) "
            f"or restore the original config.")
    if sha256_text_file(path) != entry["sha256"]:
        raise RuntimeError(f"Manifest {path} does not match its recorded hash (edited by hand?)")
    return read_jsonl(path)


def load_tasks(family_cfg: dict, split: str, limit: int | None = None):
    records = load_split(family_cfg, split)
    if limit is not None:
        records = records[:limit]
    return make_family(family_cfg).tasks_from_records(records)


def _lock_path(family_cfg: dict) -> Path:
    return manifest_dir(family_cfg) / "LOCK.json"


def _read_lock(family_cfg: dict) -> dict | None:
    path = _lock_path(family_cfg)
    return read_json(path) if path.exists() else None


def lock_final_splits(family_cfg: dict, protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict:
    """Freeze the final test manifests and the protocol file (run once, after the pilot)."""
    if _read_lock(family_cfg):
        raise RuntimeError(f"{_lock_path(family_cfg)} already exists; locks are never overwritten")
    finals = [s for s in split_names(family_cfg) if is_final_split(family_cfg, s)]
    write_manifests(family_cfg, finals)
    index = read_json(_index_path(family_cfg))
    lock = {
        "family": family_cfg["name"],
        "locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "splits": {s: index["splits"][s]["sha256"] for s in finals},
        "protocol_file": str(Path(protocol_path).relative_to(REPO_ROOT)) if Path(protocol_path).is_relative_to(REPO_ROOT) else str(protocol_path),
        "protocol_sha256": sha256_text_file(protocol_path),
        "generator_signature": generator_signature(family_cfg),
    }
    write_json(lock, _lock_path(family_cfg))
    return lock


def verify_lock(family_cfg: dict, split: str, protocol_path: str | Path = DEFAULT_PROTOCOL,
                allow_protocol_change: bool = False) -> dict:
    """Raise unless ``split`` is a locked final split with unchanged manifest and protocol."""
    lock = _read_lock(family_cfg)
    if lock is None:
        raise PermissionError(
            f"Final split {split!r} of {family_cfg['name']} is not locked. Finish the pilot, finalise "
            f"protocol/protocol.yaml, then run `icrl lock --family ...` before touching final tests.")
    if split not in lock["splits"]:
        raise PermissionError(f"Split {split!r} is not part of the lock for {family_cfg['name']}")
    path = manifest_dir(family_cfg) / f"{split}.jsonl"
    if sha256_text_file(path) != lock["splits"][split]:
        raise PermissionError(f"Manifest {path} changed after locking")
    if sha256_text_file(protocol_path) != lock["protocol_sha256"] and not allow_protocol_change:
        raise PermissionError(
            "protocol/protocol.yaml changed after locking. Revert it, or pass --allow-protocol-change "
            "and document the deviation in protocol/DEVIATIONS.md.")
    return lock
