"""Build, cache and verify pretraining datasets.

A dataset is identified by everything that determines its content: the
generator signature, the split manifest hash, the relevant ``family.data``
section and the generator version. Its directory name embeds a hash of that
signature, so changing any input produces a new dataset instead of silently
reusing a stale one::

    <data_root>/<family>/<kind>-<signature hash>/<split>.npz   (+ .json meta)

Data kinds
----------
dpt    histories + optimal-action labels (bandit logger mixture / Dark Room roll-in)
ad     tabular learning histories (Algorithm Distillation, CV-ICRL)
prior  per-arm features and true arm means (Gaussian prior probe)
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import GENERATOR_VERSION
from ..envs import make_family
from ..envs.bandit import N_ROLES, BanditTasks
from ..tasks.manifests import generator_signature, load_split
from ..utils.hashing import sha256_arrays, sha256_json
from ..utils.io import load_arrays, read_json, save_arrays, write_json
from ..utils.platform import default_data_root, manifests_root
from .bandit_loggers import simulate_logger_mixture
from .darkroom_data import dpt_rollin
from .teachers import learning_histories


def data_kind(cfg: dict) -> str:
    return cfg["method"]["data_kind"]


def _data_section(cfg: dict, kind: str) -> dict:
    return ((cfg["family"].get("data") or {}).get(kind) or {})


def dataset_signature(cfg: dict, split: str) -> dict:
    fam = cfg["family"]
    kind = data_kind(cfg)
    index = read_json(manifests_root() / fam["name"] / "index.json")
    data_cfg = _data_section(cfg, kind)
    if kind == "dpt" and data_cfg.get("rollin") == "teacher" and "teachers" not in data_cfg:
        # the teacher roll-in borrows the AD teacher mixture: it is part of what the data depends on
        data_cfg = {**data_cfg, "teachers": ((fam.get("data") or {}).get("ad") or {}).get("teachers")}
    return {
        "generator": generator_signature(fam),
        "split": split,
        "manifest_sha256": index["splits"][split]["sha256"],
        "kind": kind,
        "data_cfg": data_cfg,
        "generator_version": GENERATOR_VERSION,
    }


def dataset_path(cfg: dict, split: str, data_root: str | Path | None = None) -> Path:
    load_split(cfg["family"], split)  # make sure the manifest exists before hashing it
    sig = dataset_signature(cfg, split)
    root = Path(data_root) if data_root else default_data_root()
    return root / cfg["family"]["name"] / f"{sig['kind']}-{sha256_json(sig)[:10]}" / f"{split}.npz"


def build_dataset(cfg: dict, split: str) -> dict[str, np.ndarray]:
    fam_cfg = cfg["family"]
    family = make_family(fam_cfg)
    tasks = family.tasks_from_records(load_split(fam_cfg, split))
    kind = data_kind(cfg)
    dcfg = _data_section(cfg, kind)

    if kind == "dpt" and isinstance(tasks, BanditTasks):
        H = int(dcfg["horizon"])
        n_hists = int(dcfg.get("n_hists", 1))
        acts, rews, comps, idx = [], [], [], []
        for j in range(n_hists):
            out = simulate_logger_mixture(tasks, H, dcfg["loggers"], "" if j == 0 else f"hist{j}/")
            acts.append(out["actions"])
            rews.append(out["rewards"])
            comps.append(out["component"])
            idx.append(np.arange(len(tasks)))
        return {
            "actions": np.concatenate(acts).astype(np.int8),
            "rewards": np.concatenate(rews).astype(np.float32),
            "component": np.concatenate(comps).astype(np.int8),
            "task_index": np.concatenate(idx).astype(np.int32),
            "descriptor": tasks.descriptor.astype(np.float32),
            "label": tasks.best_arm.astype(np.int8),
            "means": tasks.means.astype(np.float32),
            "regime": tasks.regime.astype(np.int8),
        }
    if kind == "dpt":
        teachers = dcfg.get("teachers") or ((fam_cfg.get("data") or {}).get("ad") or {}).get("teachers")
        out = dpt_rollin(tasks, int(dcfg["context_len"]), int(dcfg.get("n_queries", 1)),
                         dcfg.get("rollin", "uniform"), teachers=teachers)
        out.update({"goals": tasks.goals.astype(np.int8), "regime": tasks.regime.astype(np.int8)})
        return out
    if kind == "ad":
        out = learning_histories(tasks, int(dcfg["n_episodes"]), dcfg["teachers"])
        out.update({"goals": tasks.goals.astype(np.int8), "regime": tasks.regime.astype(np.int8)})
        return out
    if kind == "prior":
        if not isinstance(tasks, BanditTasks) or tasks.roles.min() < 0:
            raise ValueError("The Gaussian prior probe needs the structured bandit family")
        B, K = tasks.means.shape
        onehot = np.zeros((B, K, N_ROLES), dtype=np.float32)
        onehot[np.arange(B)[:, None], np.arange(K)[None, :], tasks.roles] = 1.0
        feats = np.concatenate([np.repeat(tasks.b[:, None, None], K, axis=1), onehot], axis=2)
        return {
            "features": feats.reshape(B * K, 1 + N_ROLES).astype(np.float32),
            "targets": tasks.means.reshape(B * K).astype(np.float32),
            "roles": tasks.roles.reshape(B * K).astype(np.int8),
            "regime": np.repeat(tasks.regime, K).astype(np.int8),
        }
    raise ValueError(f"Unknown data kind {kind!r}")


def get_dataset(cfg: dict, split: str, data_root: str | Path | None = None,
                rebuild: bool = False, verbose: bool = True) -> dict[str, np.ndarray]:
    """Load a cached dataset (verifying its hash) or build and cache it."""
    path = dataset_path(cfg, split, data_root)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and not rebuild:
        arrays = load_arrays(path)
        meta = read_json(meta_path)
        if sha256_arrays(arrays) != meta["data_sha256"]:
            raise RuntimeError(f"Cached dataset {path} is corrupt (hash mismatch); delete it to rebuild")
        return arrays
    t0 = time.time()
    arrays = build_dataset(cfg, split)
    save_arrays(path, arrays)
    meta = {
        "signature": dataset_signature(cfg, split),
        "data_sha256": sha256_arrays(arrays),
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
        "build_seconds": round(time.time() - t0, 2),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(meta, meta_path)
    if verbose:
        print(f"[data] built {path} in {meta['build_seconds']}s  sha256={meta['data_sha256'][:12]}")
    check_reference_hash(path, meta["data_sha256"])
    return arrays


def reference_key(path: Path) -> str:
    return "/".join(path.parts[-3:])          # <family>/<kind>-<signature>/<split>.npz


def check_reference_hash(path: Path, sha: str) -> None:
    """Compare with the hash committed in manifests/data_hashes.json (cross-platform check).

    A mismatch is reported loudly but is not fatal: SIMD paths for log/sqrt can differ
    by one ulp across CPUs, which may flip an exact tie in a logger. The run records
    its own data hash either way.
    """
    ref_path = manifests_root() / "data_hashes.json"
    if not ref_path.exists():
        return
    expected = read_json(ref_path).get(reference_key(path))
    if expected and expected != sha:
        import warnings

        warnings.warn(f"Dataset {reference_key(path)} hash {sha[:12]} differs from the committed reference "
                      f"{expected[:12]} (numpy/CPU difference?). The run records the hash it actually used.")


def dataset_hash(cfg: dict, split: str, data_root: str | Path | None = None) -> str:
    path = dataset_path(cfg, split, data_root)
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        get_dataset(cfg, split, data_root)
    return read_json(meta_path)["data_sha256"]
