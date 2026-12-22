"""Combine the original fine-tuning seeds 0–2 with the extension seeds 3–5."""
from __future__ import annotations

from pathlib import Path

E2_EXPERIMENTS = ("e2_eval", "e2_ext_eval")
EXTENDED = E2_EXPERIMENTS != ("e2_eval",)
FIRST_EXT_SEED = 3                 # seeds 0-2: workshop (e2_eval); 3+: protocol/seed_extension


def expand(*experiments: str) -> list[str]:
    """Experiment list with ``e2_eval`` replaced by every configured fine-tuned experiment, order kept."""
    out: list[str] = []
    for e in experiments:
        out.extend(E2_EXPERIMENTS if e == "e2_eval" else (e,))
    return out


def analysis_tables(runs: Path, *experiments: str, phase: str = "final") -> Path:
    """Tables folder written by ``icrl llm analyze --experiments <expanded list>``."""
    return Path(runs) / "llm_analysis" / "-".join(expand(*experiments)) / phase / "tables"


def e2_candidate_dirs(runs: Path) -> list[Path]:
    """Fine-tuned candidate folders (``<recipe>__s<k>-c<ckpt>``) over all configured experiments, sorted by name."""
    dirs = [d for e in E2_EXPERIMENTS for d in (Path(runs) / e).glob("*__s*-c*") if d.is_dir()]
    names = [d.name for d in dirs]
    dup = sorted({n for n in names if names.count(n) > 1})
    assert not dup, f"candidate in more than one experiment: {dup}"
    return sorted(dirs, key=lambda d: d.name)


def e2_dir(runs: Path, candidate: str) -> Path:
    """The folder of one fine-tuned candidate, whichever configured experiment holds it."""
    hits = [Path(runs) / e / candidate for e in E2_EXPERIMENTS if (Path(runs) / e / candidate).is_dir()]
    assert len(hits) == 1, (candidate, hits)
    return hits[0]


def group_rng(shared, group: dict, stage: str):
    """Random stream for one analysis group.

    Workshop groups keep drawing from the shared stream in the original order. Groups added by the A1 extension
    (fine-tuned seeds >= 3) get their own stream, keyed by stage and label, so adding them leaves every earlier
    group's Monte Carlo draws (split halves, replay orders, task subsamples) exactly as before.
    """
    import zlib

    import numpy as np

    if group["pool"] == "e2" and int(group["group"]) >= FIRST_EXT_SEED:
        return np.random.default_rng([zlib.crc32(f"{stage}|{group['label']}".encode()), 20261116])
    return shared
