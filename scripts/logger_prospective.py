"""Fit, lock, check and score the prospective logger study (ICML plan A3 + C3; protocol/icml/logger_prospective/).

    python scripts/logger_prospective.py fit        # workshop-era groups -> boundary.json + predictions.csv (CPU)
    python scripts/logger_prospective.py lock       # write LOCK.json (commit it before reading any new-seed result)
    python scripts/logger_prospective.py check      # first job of the A3 queue: hashes match, lock committed
    python scripts/logger_prospective.py score --tables <dir>   # new seeds, after the A3 runs (refuses without lock)
    python scripts/logger_prospective.py selftest   # synthetic data through fit and score

Inputs share the schema written by paper/workshop/scripts/analyze_t1.py (text_candidates.csv, text_selection.csv) and
paper/workshop/scripts/analyze_logger_sweep.py (per_group.csv). The fit reads the committed workshop tables only; no
file from seeds s3 and later is read before the lock. Hashes ignore line endings, so Windows and Colab agree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "protocol/icml/logger_prospective"
PROTOCOL = FOLDER / "PROTOCOL.md"
LOCK = FOLDER / "LOCK.json"
BOUNDARY = FOLDER / "boundary.json"
PREDICTIONS = FOLDER / "predictions.csv"
WORKSHOP = REPO / "paper/workshop/tables"

ENVS = ("faultloc", "clinic", "text_bandit")
LOGGERS = ("uniform", "infogain", "greedy", "mix")
VARIANTS = ("curve", "full")
THRESHOLD = 0.10
FIT_SEEDS = (0, 1, 2)
NEW_SEEDS = (3, 4, 5)              # stage B of protocol/icml/e2_ext; stage C (6-9) is scored too if it runs
N_BOOT, N_PERM, RNG_SEED = 10_000, 10_000, 20261116
KEY = ["env", "group", "logger", "variant"]


# --------------------------------------------------------------------------------------------- features

def load_groups(candidates: Path, selection: Path, per_group: Path) -> pd.DataFrame:
    """One row per selection group (env x fine-tuned seed x logger x history variant) with features and outcome.

    x  = median over candidates of B_own minus B_logger: the exact reader's loss on the pool's own histories less its
         loss on logger histories. Negative means the logger is less informative than the typical candidate.
    y  = log(sd_i D_info / sd_i U): collection spread relative to use spread across the pool's candidates.
    fail = 1 if the logger's pick has excess online test loss (test_q50) >= 0.10.
    """
    c = pd.read_csv(candidates)
    s = pd.read_csv(selection)
    p = pd.read_csv(per_group)
    c, s = c[c.group.str.startswith("ft_s")], s[s.group.str.startswith("ft_s")]
    p = p[p.pool == "e2"].rename(columns={"score": "variant"}).copy()
    p["group"] = "ft_s" + p.group.astype(int).astype(str)
    f = (c.groupby(KEY).agg(B_own_med=("B_own", "median"), B_logger=("B_logger", "first"), K=("candidate", "nunique"))
         .reset_index())
    f["x"] = f.B_own_med - f.B_logger
    d = (s[KEY + ["sd_U", "sd_D_info", "same", "info_pen", "read_pen"]].merge(f, on=KEY)
         .merge(p[KEY + ["excess"]], on=KEY))
    d["y"] = np.log(d.sd_D_info / d.sd_U)
    d["fail"] = (d.excess >= THRESHOLD).astype(int)
    d["seed"] = d.group.str.removeprefix("ft_s").astype(int)
    return d.sort_values(KEY).reset_index(drop=True)


def predict(boundary: dict, d: pd.DataFrame) -> np.ndarray:
    eta = boundary["intercept"] + boundary["coef_x"] * d.x.to_numpy() + boundary["coef_y"] * d.y.to_numpy()
    return 1 / (1 + np.exp(-eta))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted as one half; nan if one class is empty."""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


# --------------------------------------------------------------------------------------------- fit (workshop data)

def fit_boundary(d: pd.DataFrame) -> dict:
    X = sm.add_constant(d[["x", "y"]].to_numpy())
    m = sm.Logit(d.fail.to_numpy(), X).fit(disp=0)
    b = {"intercept": float(m.params[0]), "coef_x": float(m.params[1]), "coef_y": float(m.params[2])}
    loso = np.zeros(len(d))
    for s in sorted(d.seed.unique()):
        tr = (d.seed != s).to_numpy()
        ms = sm.Logit(d.fail.to_numpy()[tr], X[tr]).fit(disp=0)
        loso[~tr] = 1 / (1 + np.exp(-(X[~tr] @ ms.params)))
    b.update({"n_groups": int(len(d)), "n_fail": int(d.fail.sum()), "fit_seeds": sorted(int(s) for s in d.seed.unique()),
              "auc_in_sample": auc(d.fail.to_numpy(), predict(b, d)),
              "auc_leave_one_seed_out": auc(d.fail.to_numpy(), loso),
              "features": "x = median_i B_own,i - B_logger; y = log(sd_i D_info / sd_i U)",
              "outcome": f"excess (test_q50) >= {THRESHOLD}", "model": "unpenalised logistic MLE (statsmodels Logit)"})
    return b


def cell_predictions(d: pd.DataFrame) -> pd.DataFrame:
    """A3 predictions per cell (env x logger x variant) from the workshop seeds.

    P1 fail: the workshop cell mean excess is >= 0.10.
    P2 dominant term: over groups whose offline pick differs from the online pick, the larger of the mean reading
       penalty and the mean information penalty ('read' or 'info'); 'none' if every group picked the online pick.
    """
    rows = []
    for (env, logger, variant), g in d.groupby(["env", "logger", "variant"]):
        diff = g[~g.same.astype(bool)]
        if len(diff) == 0:
            dom = "none"
        else:
            dom = "read" if diff.read_pen.mean() > diff.info_pen.mean() else "info"
        rows.append({"env": env, "logger": logger, "variant": variant, "workshop_excess": g.excess.mean(),
                     "workshop_groups_above": int(g.fail.sum()), "n_workshop": len(g),
                     "pred_fail": int(g.excess.mean() >= THRESHOLD), "pred_dominant": dom})
    return pd.DataFrame(rows)


def cmd_fit() -> None:
    d = load_groups(WORKSHOP / "t1/text_candidates.csv", WORKSHOP / "t1/text_selection.csv",
                    WORKSHOP / "logger_sweep/per_group.csv")
    assert set(d.seed) == set(FIT_SEEDS), f"fit must use workshop seeds only, got {sorted(set(d.seed))}"
    b = fit_boundary(d)
    BOUNDARY.write_text(json.dumps(b, indent=2) + "\n", encoding="utf-8")
    cells = cell_predictions(d)
    cells.to_csv(PREDICTIONS, index=False, float_format="%.6f", lineterminator="\n")
    print(json.dumps(b, indent=2))
    print(cells.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {BOUNDARY.relative_to(REPO)} and {PREDICTIONS.relative_to(REPO)}")


# --------------------------------------------------------------------------------------------- score (new seeds)

def cluster_boot_auc(d: pd.DataFrame, p: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile interval for AUC, resampling (env, seed) clusters: the loggers and variants of one fine-tuned
    seed in one environment share candidates, so they are not independent."""
    clusters = d.groupby(["env", "seed"]).indices
    keys = list(clusters)
    vals = []
    for _ in range(N_BOOT):
        idx = np.concatenate([clusters[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        a = auc(d.fail.to_numpy()[idx], p[idx])
        if not np.isnan(a):
            vals.append(a)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def calibration(y: np.ndarray, p: np.ndarray) -> dict:
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    out = {"brier": float(np.mean((p - y) ** 2)), "mean_pred": float(p.mean()), "obs_rate": float(y.mean())}
    if 0 < y.sum() < len(y):
        m = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
        out.update({"cal_intercept": float(m.params[0]), "cal_slope": float(m.params[1])})
    return out


def score(d: pd.DataFrame, boundary: dict, cells: pd.DataFrame, rng: np.random.Generator) -> dict:
    new = d[~d.seed.isin(FIT_SEEDS)].copy()
    assert len(new), "no new-seed groups in the tables"
    # C3: out-of-sample discrimination and calibration of the locked boundary
    p = predict(boundary, new)
    lo, hi = cluster_boot_auc(new, p, rng)
    c3 = {"n_groups": int(len(new)), "n_fail": int(new.fail.sum()), "seeds": sorted(int(s) for s in new.seed.unique()),
          "auc": auc(new.fail.to_numpy(), p), "auc_lo": lo, "auc_hi": hi, **calibration(new.fail.to_numpy(), p)}
    c3["supported"] = bool(lo > 0.5)
    # A3 P1: per-cell fail predictions against the new-seed cell means
    obs = (new.groupby(["env", "logger", "variant"])
           .agg(new_excess=("excess", "mean"), n_new=("excess", "size")).reset_index())
    m = cells.merge(obs, on=["env", "logger", "variant"], how="inner")
    m["obs_fail"] = (m.new_excess >= THRESHOLD).astype(int)
    hits = int((m.pred_fail == m.obs_fail).sum())
    perm = np.array([(rng.permutation(m.pred_fail.to_numpy()) == m.obs_fail.to_numpy()).sum() for _ in range(N_PERM)])
    rho = spearmanr(m.workshop_excess, m.new_excess).statistic if len(m) > 2 else np.nan
    p1 = {"n_cells": int(len(m)), "hits": hits, "p_perm": float((1 + (perm >= hits).sum()) / (1 + N_PERM)),
          "spearman_workshop_vs_new": float(rho)}
    # A3 P2: dominant T1 term of offline picks that differ from the online pick, per new group
    g = new[~new.same.astype(bool)].merge(cells[["env", "logger", "variant", "pred_dominant"]],
                                          on=["env", "logger", "variant"])
    g = g[g.pred_dominant != "none"]
    g["obs_dominant"] = np.where(g.read_pen > g.info_pen, "read", "info")
    p2 = {"n_groups": int(len(g)), "hits": int((g.obs_dominant == g.pred_dominant).sum())}
    return {"C3": c3, "A3_P1": p1, "A3_P2": p2, "cells": m}


# --------------------------------------------------------------------------------------------- lock / check

def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def cmd_lock() -> None:
    if LOCK.exists():
        raise SystemExit(f"{LOCK} exists: record changes in DEVIATIONS.md instead")
    if "Status: DRAFT" in PROTOCOL.read_text(encoding="utf-8"):
        raise SystemExit("PROTOCOL.md still says 'Status: DRAFT': finalise it first")
    for f in (BOUNDARY, PREDICTIONS):
        if not f.exists():
            raise SystemExit(f"missing {f.name}: run `fit` first")
    lock = {"locked_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "code_commit": git("rev-parse", "HEAD"),
            "protocol_sha256": file_sha(PROTOCOL), "analysis_sha256": file_sha(Path(__file__)),
            "boundary_sha256": file_sha(BOUNDARY), "predictions_sha256": file_sha(PREDICTIONS),
            "workshop_inputs_sha256": {str(p.relative_to(REPO)).replace("\\", "/"): file_sha(p) for p in
                                       (WORKSHOP / "t1/text_candidates.csv", WORKSHOP / "t1/text_selection.csv",
                                        WORKSHOP / "logger_sweep/per_group.csv")},
            "boundary": json.loads(BOUNDARY.read_text(encoding="utf-8")),
            "threshold": THRESHOLD, "new_seeds": list(NEW_SEEDS), "rng_seed": RNG_SEED}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2))
    print(f"\nwrote {LOCK.relative_to(REPO)}: commit it before reading any seed >= 3 result")


def cmd_check() -> None:
    if not LOCK.exists():
        raise SystemExit("no LOCK.json: not locked")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    bad = [name for name, path, key in (("PROTOCOL.md", PROTOCOL, "protocol_sha256"),
                                        ("analysis script", Path(__file__), "analysis_sha256"),
                                        ("boundary.json", BOUNDARY, "boundary_sha256"),
                                        ("predictions.csv", PREDICTIONS, "predictions_sha256"))
           if file_sha(path) != lock[key]]
    bad = [f"{b} changed since the lock" for b in bad]
    if git("ls-files", str(LOCK)) == "":
        bad.append("LOCK.json is not committed")
    if bad:
        raise SystemExit("LOCK CHECK FAILED:\n  " + "\n  ".join(bad))
    print(f"lock ok (locked {lock['locked_at_utc']}, commit {lock['code_commit'][:7]})")


def cmd_score(tables: Path) -> None:
    cmd_check()
    d = load_groups(tables / "text_candidates.csv", tables / "text_selection.csv", tables / "per_group.csv")
    boundary = json.loads(BOUNDARY.read_text(encoding="utf-8"))
    cells = pd.read_csv(PREDICTIONS)
    r = score(d, boundary, cells, np.random.default_rng(RNG_SEED))
    print("C3 (locked boundary, out of sample):", json.dumps(r["C3"], indent=2))
    print("A3 P1 (cell fail predictions):", json.dumps(r["A3_P1"], indent=2))
    print("A3 P2 (dominant T1 term):", json.dumps(r["A3_P2"], indent=2))
    print(r["cells"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# --------------------------------------------------------------------------------------------- selftest

def synthetic(seeds: tuple[int, ...], rng: np.random.Generator, signal: float) -> pd.DataFrame:
    rows = []
    for env in ENVS:
        for s in seeds:
            for lg in LOGGERS:
                for v in VARIANTS:
                    x, y = rng.normal(0, 0.15), rng.normal(1, 0.5)
                    pf = 1 / (1 + np.exp(-(-1 - signal * 6 * x + signal * 1.0 * (y - 1))))
                    fail = rng.random() < pf
                    rows.append({"env": env, "group": f"ft_s{s}", "logger": lg, "variant": v, "seed": s, "x": x, "y": y,
                                 "excess": 0.3 if fail else 0.0, "fail": int(fail), "same": not fail,
                                 "info_pen": rng.random() * 0.1, "read_pen": rng.random() * 0.2})
    return pd.DataFrame(rows)


def cmd_selftest() -> None:
    rng = np.random.default_rng(0)
    work, new = synthetic(FIT_SEEDS, rng, 1.0), synthetic(NEW_SEEDS, rng, 1.0)
    b = fit_boundary(work)
    assert b["coef_x"] < 0 and b["coef_y"] > 0, b
    r = score(pd.concat([work, new]), b, cell_predictions(work), np.random.default_rng(1))
    assert r["C3"]["auc"] > 0.6, r["C3"]
    null = synthetic(NEW_SEEDS, rng, 0.0)
    rn = score(pd.concat([work, null]), b, cell_predictions(work), np.random.default_rng(2))
    print(f"selftest ok: fit AUC {b['auc_in_sample']:.2f}, new AUC {r['C3']['auc']:.2f} "
          f"[{r['C3']['auc_lo']:.2f}, {r['C3']['auc_hi']:.2f}], null AUC {rn['C3']['auc']:.2f} "
          f"[{rn['C3']['auc_lo']:.2f}, {rn['C3']['auc_hi']:.2f}]")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "lock", "check", "selftest"):
        sub.add_parser(name)
    sc = sub.add_parser("score")
    sc.add_argument("--tables", type=Path, required=True,
                    help="folder with text_candidates.csv, text_selection.csv, per_group.csv covering the new seeds")
    a = ap.parse_args(argv)
    {"fit": cmd_fit, "lock": cmd_lock, "check": cmd_check, "selftest": cmd_selftest}.get(a.cmd, lambda: None)()
    if a.cmd == "score":
        cmd_score(a.tables)


if __name__ == "__main__":
    sys.exit(main())
