"""Prospective logger study (held-out prediction, protocol/logger_prediction/): score the locked predictions.

Runs the locked scorer (scripts/logger_prospective.py, unchanged and hash-checked) on the six-seed tables and writes
its output for the paper. Inputs, all CPU and already on disk after the A3 queue:

    python analysis/analyze_decomposition.py
    python analysis/analyze_logger_sweep.py
    python analysis/analyze_logger_prospective.py

Reads tables/decomposition/{text_candidates,text_selection}.csv and tables/logger_sweep/per_group.csv. Writes
tables/logger_prospective/{score.json,cells.csv,groups.csv} and tables/logger_prospective_log.txt.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
HERE = REPO
sys.path.insert(0, str(REPO / "scripts"))
import logger_prospective as LP  # noqa: E402

T1 = HERE / "tables" / "decomposition"
SWEEP = HERE / "tables" / "logger_sweep"
OUT = HERE / "tables" / "logger_prospective"
LOG = HERE / "tables" / "logger_prospective_log.txt"


def main() -> None:
    # Source distributions have no Git index. Verify the locked content directly.
    # Resolve archived inputs here so the preregistered scorer stays byte-identical.
    folder = REPO / "protocol/logger_prediction"
    lock = json.loads((folder / "LOCK.json").read_text(encoding="utf-8"))
    for path, key in [((folder / "PROTOCOL.md"), "protocol"), (Path(LP.__file__), "analysis"),
                      ((folder / "boundary.json"), "boundary"), ((folder / "predictions.csv"), "predictions")]:
        if LP.file_sha(path) != lock[key + "_sha256"]:
            raise SystemExit(f"Locked file changed: {path}")
    with tempfile.TemporaryDirectory() as tmp:              # the scorer reads one folder; same files, same order
        t = Path(tmp)
        for src in (T1 / "text_candidates.csv", T1 / "text_selection.csv", SWEEP / "per_group.csv"):
            shutil.copy(src, t / src.name)
        d = LP.load_groups(t / "text_candidates.csv", t / "text_selection.csv", t / "per_group.csv")
    boundary = json.loads((folder / "boundary.json").read_text(encoding="utf-8"))
    cells = pd.read_csv((folder / "predictions.csv"))
    r = LP.score(d, boundary, cells, np.random.default_rng(LP.RNG_SEED))

    new = d[~d.seed.isin(LP.FIT_SEEDS)].copy()
    new["p_fail"] = LP.predict(boundary, new)
    m = r["cells"]
    m["hit"] = m.pred_fail == m.obs_fail
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT / "cells.csv", index=False, float_format="%.6f", lineterminator="\n")
    new[LP.KEY + ["seed", "x", "y", "p_fail", "excess", "fail", "same", "info_pen", "read_pen"]].to_csv(
        OUT / "groups.csv", index=False, float_format="%.6f", lineterminator="\n")
    summary = {k: r[k] for k in ("C3", "A3_P1", "A3_P2")}
    summary["workshop_fail_rate"] = boundary["n_fail"] / boundary["n_groups"]
    (OUT / "score.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    c3, p1, p2 = r["C3"], r["A3_P1"], r["A3_P2"]
    lines = [
        "Prospective logger study (A3 + C3), locked boundary and cell predictions scored on seeds 3-5",
        f"C3 boundary: AUC {c3['auc']:.3f} [{c3['auc_lo']:.3f}, {c3['auc_hi']:.3f}] over {c3['n_groups']} groups "
        f"({c3['n_fail']} fail), supported={c3['supported']}; in-sample {boundary['auc_in_sample']:.3f}, "
        f"leave-one-seed-out {boundary['auc_leave_one_seed_out']:.3f}",
        f"   calibration: Brier {c3['brier']:.3f}, mean predicted {c3['mean_pred']:.3f} vs observed {c3['obs_rate']:.3f} "
        f"(workshop {summary['workshop_fail_rate']:.3f}), intercept {c3['cal_intercept']:.3f}, slope {c3['cal_slope']:.3f}",
    ]
    cur = new[new.variant == "curve"]
    a = LP.auc(cur.fail.to_numpy(), cur.p_fail.to_numpy())
    lines.append(f"   secondary, curve only: AUC {a:.3f} over {len(cur)} groups ({int(cur.fail.sum())} fail)")
    lines.append(f"A3 P1 cells: {p1['hits']}/{p1['n_cells']} hits, permutation p {p1['p_perm']:.4f}, "
                 f"Spearman workshop vs new {p1['spearman_workshop_vs_new']:.3f}")
    for row in m[~m.hit].itertuples():
        lines.append(f"   miss {row.env} {row.logger} {row.variant}: predicted {'fail' if row.pred_fail else 'pass'}, "
                     f"workshop {row.workshop_excess:.3f} -> new {row.new_excess:.3f}")
    pf = m[m.pred_fail == 1]
    lines.append(f"   predicted-fail cells that failed: {int(pf.obs_fail.sum())}/{len(pf)}; "
                 f"predicted-pass cells that passed: {int((1 - m[m.pred_fail == 0].obs_fail).sum())}/{int((m.pred_fail == 0).sum())}")
    lines.append(f"A3 P2 dominant term: {p2['hits']}/{p2['n_groups']} groups match")
    lines.append("Per cell (new = mean over seeds 3-5)")
    lines.append(m.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    text = "\n".join(lines)
    print(text)
    LOG.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
