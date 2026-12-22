"""Analysis of the BoxingGym zoo run (protocol/boxinggym/ZOO_PROTOCOL.md, Sections 4 to 8).

Two stages, run locally on CPU after ``scripts/pull_runs.ps1`` and ``scripts/boxing_swap.py runs/boxing/zoo``::

    PYTHONPATH=src python -m icrl_misrank.boxing.analysis eligibility runs/boxing/zoo
    git add -f runs/boxing/zoo/eligibility.json && git commit      # before any test statistic
    PYTHONPATH=src python -m icrl_misrank.boxing.analysis test runs/boxing/zoo

``eligibility`` reads validation episodes only: format rules (Section 5), eligibility (Section 6) and the frozen
validation picks (Section 7), written to ``eligibility.json``. ``test`` refuses to run unless that file is tracked by
git and unchanged, then computes Z1 to Z3, B4 to B6, the decomposition, the raw-scale sensitivity analyses and the
adaptive selectors, written to ``<root>/analysis/``. Pure NumPy/pandas/SciPy, no BoxingGym import.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ENVS = ["death_process", "dugongs", "peregrines", "irt", "hyperbolic_temporal_discount", "location_finding"]
DESCRIPTIVE_ONLY = {"location_finding"}
BINARY = {"irt", "hyperbolic_temporal_discount"}
EPS = {"death_process": 2.861, "dugongs": 0.0033907273069259305, "peregrines": 15.234,
       "location_finding": 0.4417566482872504}                    # Section 4, scripts/boxing_metric_constants.py
MODES = ["online", "offline", "shuffled", "zero"]
ORDER = ["qwen3-8b", "llama3.1-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma3-12b", "phi4", "olmo3-7b-instruct",
         "qwen3-4b", "gemma3-4b", "llama3.2-3b", "olmo3-7b-sft", "olmo3-7b-dpo"]
SIZE_B = {"qwen3-8b": 8.0, "llama3.1-8b": 8.0, "qwen3-14b": 14.0, "qwen3-32b-fp8": 32.0, "gemma3-12b": 12.0,
          "phi4": 14.0, "olmo3-7b-instruct": 7.0, "qwen3-4b": 4.0, "gemma3-4b": 4.0, "llama3.2-3b": 3.2,
          "olmo3-7b-sft": 7.0, "olmo3-7b-dpo": 7.0}
N_TASKS = 30
N_EVALS = 10
GATE, USE_FLOOR, GAIN_FLOOR, MIN_CANDS, THRESHOLD = 0.90, 0.25, 0.8, 3, 0.10
REPO = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------- loading

def _jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load(root: Path, splits: tuple[str, ...]) -> tuple[dict, dict]:
    """Latest ok episode and its swap line per (candidate, env, seed, mode), for the given splits only."""
    eps, swap = {}, {}
    for cand_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("analysis")):
        for env in ENVS:
            for r in _jsonl(cand_dir / f"{env}.jsonl"):
                if r.get("split") not in splits:
                    continue
                if r.get("status") == "ok":
                    eps[(cand_dir.name, env, r["seed"], r["mode"])] = r
                elif r.get("status") == "context_overflow":            # deviation D2: no parsed answer
                    eps.setdefault((cand_dir.name, env, r["seed"], r["mode"]),
                                   {**r, "errors": [None] * N_EVALS, "successes": [], "overflow": True})
            for r in _jsonl(cand_dir / "swap" / f"{env}.jsonl"):
                if r.get("status") == "ok":
                    swap[(cand_dir.name, env, r["seed"], r["mode"])] = r
    return eps, swap


def shared_swap(swap: dict, mode: str) -> dict:
    """Per (env, seed): the swap's per-question errors on a data state shared by all candidates (offline, zero)."""
    out = {}
    for (_, env, seed, m), r in swap.items():
        if m == mode:
            out.setdefault((env, seed), r["swap_errors"])
    return out


def metric(env: str, e_agent: float, e_ref: float) -> float:
    if env in BINARY:
        return e_agent - e_ref
    return math.log(e_agent + EPS[env]) - math.log(e_ref + EPS[env])


def task_table(eps: dict, swap: dict) -> pd.DataFrame:
    """One row per (candidate, env, split, seed): raw errors per mode, the swap references and the primary metric."""
    logger, zero = shared_swap(swap, "offline"), shared_swap(swap, "zero")
    keys = sorted({(c, e, s) for c, e, s, _ in eps})
    rows = []
    for c, env, seed in keys:
        z = zero.get((env, seed))
        lg = logger.get((env, seed))
        row = {"candidate": c, "env": env, "seed": seed, "missing_reference": z is None or lg is None}
        for m in MODES:
            r = eps.get((c, env, seed, m))
            if r is None:
                continue
            row["split"] = r["split"]
            row[f"overflow_{m}"] = bool(r.get("overflow", False))
            raw = r["errors"]
            row[f"parse_{m}"] = sum(x is not None for x in raw) / len(raw)
            if m == "online":
                row["design_valid_online"] = float(np.mean(r["successes"])) if r["successes"] else np.nan
            if z is not None:                                      # Section 4: unparsed -> the swap's prior answer
                filled = [x if x is not None else z[i] for i, x in enumerate(raw)]
                row[f"E_{m}"] = float(np.mean(filled))
            row[f"tokens_{m}"] = r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
            row[f"wall_{m}"] = r.get("wall_s", np.nan)
        if lg is not None:
            row["E_swap_logger"] = float(np.mean(lg))
        if z is not None:
            row["E_swap_zero"] = float(np.mean(z))
        own = swap.get((c, env, seed, "online"))
        if own is not None:
            row["E_swap_own"] = float(np.mean(own["swap_errors"]))
        if lg is not None:
            for m in MODES:
                if f"E_{m}" in row:
                    row[f"e_{m}"] = metric(env, row[f"E_{m}"], row["E_swap_logger"])
            if "E_swap_own" in row:
                row["missing"] = metric(env, row["E_swap_own"], row["E_swap_logger"])
                if "E_online" in row:
                    row["misread_online"] = metric(env, row["E_online"], row["E_swap_own"])
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- eligibility (validation only)

def candidate_status(root: Path, tt_valid: pd.DataFrame, tt_test_counts: dict) -> dict:
    """Format gate (format_gate.json from run.py) and completeness (all validation and test episodes ok)."""
    out = {}
    expected = N_TASKS * len(ENVS) * len(MODES)
    for c in ORDER:
        d = root / c
        if not d.is_dir():
            out[c] = {"status": "not run"}
            continue
        gate = json.loads((d / "format_gate.json").read_text()) if (d / "format_gate.json").exists() else None
        n_valid = int(sum(tt_valid.loc[tt_valid.candidate == c, [f"E_{m}" for m in MODES if f"E_{m}" in tt_valid]]
                          .notna().sum())) if len(tt_valid) else 0
        n_test = tt_test_counts.get(c, 0)
        if gate is None:
            status = "incomplete"
        elif not gate["pass"]:
            status = "format gate failed"
        elif n_valid < expected or n_test < expected:
            status = "incomplete"
        else:
            status = "included"
        out[c] = {"status": status, "gate": gate, "valid_episodes": n_valid, "test_episodes": n_test,
                  "expected_per_split": expected}
    return out


def env_cells(tt: pd.DataFrame, included: list[str], env: str) -> list[str]:
    """Candidates passing the per-environment format rule (Section 5) on validation."""
    keep = []
    for c in included:
        d = tt[(tt.candidate == c) & (tt.env == env)]
        if len(d) == 0:
            continue
        ok = (d.design_valid_online.mean() >= GATE and d.parse_online.mean() >= GATE
              and d.parse_offline.mean() >= GATE)
        if ok:
            keep.append(c)
    return keep


def pick(means: dict) -> str:
    """Lowest mean; ties (1e-12) to the smaller model, then the name."""
    best = min(means.values())
    tied = [c for c, v in means.items() if v <= best + 1e-12]
    return sorted(tied, key=lambda c: (SIZE_B.get(c, 1e9), c))[0]


def overflow_candidates(root: Path, splits: tuple[str, ...]) -> set:
    """Candidates with any context-overflow episode (status field only)."""
    out = set()
    for cand_dir in (p for p in root.iterdir() if p.is_dir() and not p.name.startswith("analysis")):
        for env in ENVS:
            if any(r.get("status") == "context_overflow" and r.get("split") in splits
                   for r in _jsonl(cand_dir / f"{env}.jsonl")):
                out.add(cand_dir.name)
    return out


def eligibility(root: Path, valid_split: str = "valid", test_split: str = "test", strict: bool = False) -> dict:
    """``strict``: the locked rule without D2, i.e. a candidate with any context overflow is excluded."""
    eps, swap = load(root, (valid_split,))
    tt = task_table(eps, swap)
    test_counts: dict = {}
    for cand_dir in (p for p in root.iterdir() if p.is_dir() and not p.name.startswith("analysis")):
        seen = {(r["env"], r["seed"], r["mode"]) for env in ENVS for r in _jsonl(cand_dir / f"{env}.jsonl")
                if r.get("status") in ("ok", "context_overflow") and r.get("split") == test_split}  # counts only
        test_counts[cand_dir.name] = len(seen)
    cands = candidate_status(root, tt, test_counts)
    overflow = overflow_candidates(root, (valid_split, test_split))
    if strict:
        for c in overflow:
            if c in cands and cands[c]["status"] == "included":
                cands[c]["status"] = "excluded: context overflow (strict sensitivity, no D2)"
    included = [c for c in ORDER if cands[c]["status"] == "included"]
    res = {"protocol": "protocol/boxinggym/ZOO_PROTOCOL.md", "valid_split": valid_split, "candidates": cands,
           "variant": "strict (locked rule, no D2)" if strict else "primary (D2)",
           "candidates_with_overflow": sorted(overflow),
           "included": included, "missing_reference_tasks": int(tt.missing_reference.sum()) if len(tt) else 0,
           "envs": {}}
    for env in ENVS:
        d = tt[tt.env == env]
        cells = env_cells(d, included, env)
        uses = {}
        for c in cells:
            dc = d[d.candidate == c]
            ez = dc.e_zero.mean()
            uses[c] = float(1 - dc.e_offline.mean() / ez) if ez > 0 else None
        valid_uses = [u for u in uses.values() if u is not None]
        best_use = max(valid_uses) if valid_uses else None
        dd = d.drop_duplicates("seed")
        gain_ratio = float(dd.E_swap_logger.mean() / dd.E_swap_zero.mean()) if len(dd) and dd.E_swap_zero.mean() > 0 \
            else None
        rules = {"min_candidates": len(cells) >= MIN_CANDS,
                 "use_floor": best_use is not None and best_use >= USE_FLOOR,
                 "bayes_gain_floor": gain_ratio is not None and gain_ratio <= GAIN_FLOOR,
                 "not_descriptive_only": env not in DESCRIPTIVE_ONLY}
        means_off = {c: float(d[d.candidate == c].e_offline.mean()) for c in cells}
        means_on = {c: float(d[d.candidate == c].e_online.mean()) for c in cells}
        res["envs"][env] = {"candidates": cells, "use": uses, "best_use": best_use,
                            "swap_logger_over_zero": gain_ratio, "rules": rules, "eligible": all(rules.values()),
                            "valid_mean_e_offline": means_off, "valid_mean_e_online": means_on,
                            "pick_S1_offline": pick(means_off) if cells else None,
                            "pick_online": pick(means_on) if cells else None}
    return res


# --------------------------------------------------------------------------- test statistics

def _require_committed(path: Path) -> None:
    rel = path.resolve().relative_to(REPO).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=REPO).returncode == 0
    if not (tracked and clean):
        raise SystemExit(f"{rel} must be committed (and unchanged) before any test statistic (protocol Section 3)")


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * v))
        out[k] = running
    return out


def t_interval(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2 or x.std(ddof=1) == 0:
        return m, m, m
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return m, m - h, m + h


def matrix(tt: pd.DataFrame, env: str, cands: list[str], col: str) -> np.ndarray:
    """Tasks x candidates (tasks in seed order, only tasks every candidate has)."""
    p = tt[tt.env == env].pivot_table(index="seed", columns="candidate", values=col)
    return p[cands].dropna().to_numpy()


def _instrument():
    spec = importlib.util.spec_from_file_location("analyze_instrument",
                                                  REPO / "analysis" / "analyze_instrument.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split_complete(root: Path, cand: str, split: str) -> bool:
    """Every episode of ``split`` final (ok or context overflow) for ``cand`` (status fields only)."""
    seen = {(r["env"], r["seed"], r["mode"]) for env in ENVS for r in _jsonl(root / cand / f"{env}.jsonl")
            if r.get("status") in ("ok", "context_overflow") and r.get("split") == split}
    return len(seen) == N_TASKS * len(ENVS) * len(MODES)


def primary_test_splits(root: Path, included: list[str]) -> tuple[list[str], str]:
    """DEVIATIONS D4: both test blocks pooled if every included candidate completed test2, else test alone."""
    missing = [c for c in included if not split_complete(root, c, "test2")]
    if not missing:
        return ["test", "test2"], "pooled test blocks (60 tasks per environment)"
    return ["test"], f"test block 1 only: test2 incomplete for {missing}"


def test_stage(root: Path, elig_path: Path, valid_split: str, test_split: str | list[str],
               reps: int = 10_000) -> dict:
    elig = json.loads(elig_path.read_text(encoding="utf-8"))
    test_splits = [test_split] if isinstance(test_split, str) else list(test_split)
    ev, sv = load(root, (valid_split,))
    et, st = load(root, tuple(test_splits))
    tv, tt = task_table(ev, sv), task_table(et, st)
    rng = np.random.default_rng(0)
    out: dict = {"test_splits": test_splits, "eligible": [e for e, v in elig["envs"].items() if v["eligible"]],
                 "envs": {}}
    p_raw = {}
    for env in ENVS:
        info = elig["envs"][env]
        cands = info["candidates"]
        r: dict = {"eligible": info["eligible"], "candidates": cands}
        if len(cands) < 2:
            out["envs"][env] = r
            continue
        on_t, off_t = matrix(tt, env, cands, "e_online"), matrix(tt, env, cands, "e_offline")
        on_v, off_v = matrix(tv, env, cands, "e_online"), matrix(tv, env, cands, "e_offline")
        i1, i2 = cands.index(info["pick_S1_offline"]), cands.index(info["pick_online"])
        diff = on_t[:, i1] - on_t[:, i2]
        excess = float(diff.mean())
        if i1 == i2:
            p = 1.0
        else:
            p = float(stats.ttest_rel(on_t[:, i1], on_t[:, i2], alternative="greater").pvalue)
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(reps)])
        sel = []
        for _ in range(2_000):                                     # selection uncertainty: redo both picks
            bv = rng.integers(0, len(on_v), len(on_v))
            bt = rng.integers(0, len(on_t), len(on_t))
            j1 = cands.index(pick(dict(zip(cands, off_v[bv].mean(0)))))
            j2 = cands.index(pick(dict(zip(cands, on_v[bv].mean(0)))))
            sel.append(on_t[bt, j1].mean() - on_t[bt, j2].mean())
        r["Z1"] = {"pick_S1_offline": info["pick_S1_offline"], "pick_online": info["pick_online"],
                   "same_pick": i1 == i2, "excess": excess, "above_threshold": excess > THRESHOLD, "p_one_sided": p,
                   "boot95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                   "boot95_with_selection": [float(np.quantile(sel, 0.025)), float(np.quantile(sel, 0.975))],
                   "oracle_test_best": cands[int(np.argmin(on_t.mean(0)))],
                   "regret_S1": float(on_t[:, i1].mean() - on_t.mean(0).min()),
                   "regret_online": float(on_t[:, i2].mean() - on_t.mean(0).min())}
        if info["eligible"]:
            p_raw[env] = p
        # Z2: ranking agreement, validity, reliability
        mo, mf = on_t.mean(0), off_t.mean(0)
        taus = []
        for _ in range(2_000):
            b = rng.integers(0, len(on_t), len(on_t))
            taus.append(stats.kendalltau(off_t[b].mean(0), on_t[b].mean(0)).statistic)
        half = stats.spearmanr(off_t[0::2].mean(0), off_t[1::2].mean(0)).statistic
        r["Z2"] = {"kendall_tau_offline_vs_online": float(stats.kendalltau(mf, mo).statistic),
                   "tau_boot95": [float(np.nanquantile(taus, 0.025)), float(np.nanquantile(taus, 0.975))],
                   "validity_spearman_valid_S1_vs_test_online": float(stats.spearmanr(off_v.mean(0), mo).statistic),
                   "reliability_split_half_offline": float(2 * half / (1 + half)) if half > -1 else None}
        # Z3, B4
        U, D = mf, mo - mf
        cov = float(np.cov(U, D, ddof=1)[0, 1])
        var_u = float(np.var(U, ddof=1))
        miss = matrix(tt, env, cands, "missing").mean(0) if "missing" in tt else np.full(len(cands), np.nan)
        r["Z3"] = {"cov_U_D": cov, "kappa": -cov / var_u if var_u > 0 else None}
        r["B4_spearman_missing_D"] = float(stats.spearmanr(miss, D).statistic) if np.isfinite(miss).all() else None
        # B5, B6 and the decomposition, per candidate
        cells = {}
        for k, c in enumerate(cands):
            d = tt[(tt.env == env) & (tt.candidate == c)]
            b5 = t_interval((d.e_shuffled - d.e_offline).dropna()) if "e_shuffled" in d else None
            b6 = t_interval((d.e_offline - d.misread_online).dropna()) if "misread_online" in d else None
            cells[c] = {"e_offline": float(d.e_offline.mean()), "e_online": float(d.e_online.mean()),
                        "misread_online": float(d.misread_online.mean()) if "misread_online" in d else None,
                        "missing": float(d.missing.mean()) if "missing" in d else None,
                        "B5_shuffled_minus_offline": b5, "B6_misread_offline_minus_online": b6}
        r["cells"] = cells
        r["B5_share_above_0"] = float(np.mean([v["B5_shuffled_minus_offline"][1] > 0 for v in cells.values()
                                               if v["B5_shuffled_minus_offline"]]))
        r["B6_share_above_0"] = float(np.mean([v["B6_misread_offline_minus_online"][1] > 0 for v in cells.values()
                                               if v["B6_misread_offline_minus_online"]]))
        # raw-scale sensitivity (mean and median error): picks on validation, excess and tau on test
        sens = {}
        for name, agg in (("raw_mean", np.mean), ("raw_median", np.median)):
            rv_on, rv_off = matrix(tv, env, cands, "E_online"), matrix(tv, env, cands, "E_offline")
            rt_on, rt_off = matrix(tt, env, cands, "E_online"), matrix(tt, env, cands, "E_offline")
            j1 = cands.index(pick(dict(zip(cands, agg(rv_off, 0)))))
            j2 = cands.index(pick(dict(zip(cands, agg(rv_on, 0)))))
            sens[name] = {"pick_S1_offline": cands[j1], "pick_online": cands[j2],
                          "excess": float(agg(rt_on[:, j1]) - agg(rt_on[:, j2])),
                          "kendall_tau": float(stats.kendalltau(agg(rt_off, 0), agg(rt_on, 0)).statistic)}
        r["sensitivity"] = sens
        out["envs"][env] = r
    adj = holm(p_raw)
    for env, p in adj.items():
        out["envs"][env]["Z1"]["p_holm"] = p
        out["envs"][env]["Z1"]["significant"] = p < 0.05
    out["adaptive"] = adaptive(tv, tt, elig, out["eligible"])
    out["cost_tokens_per_task_valid"] = {
        c: {m: float(tv.loc[tv.candidate == c, f"tokens_{m}"].mean()) for m in MODES if f"tokens_{m}" in tv}
        for c in elig["included"]}
    return out, tv, tt


def adaptive(tv: pd.DataFrame, tt: pd.DataFrame, elig: dict, envs: list[str], reps: int = 1_000) -> dict:
    """Secondary selectors (Section 7) at 10/25/50% of the full online validation budget; regret on test."""
    inst = _instrument()
    rng = np.random.default_rng(0)
    out = {}
    for env in envs:
        cands = elig["envs"][env]["candidates"]
        L = matrix(tv, env, cands, "e_online")
        best = matrix(tt, env, cands, "e_online").mean(0)
        res = {}
        for frac in (0.10, 0.25, 0.50):
            budget = int(round(frac * L.size))
            for name, fn in (("uniform", inst._pick_uniform), ("successive halving", inst._pick_sh),
                             ("LUCB", inst._pick_lucb)):
                regrets = [best[fn(L, budget, rng)] - best.min() for _ in range(reps)]
                res[f"{name} @{int(frac * 100)}%"] = float(np.mean(regrets))
        out[env] = res
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["eligibility", "test"])
    ap.add_argument("root", help="runs/boxing/zoo")
    ap.add_argument("--valid-split", default="valid")
    ap.add_argument("--test-split", nargs="+", default=None,
                    help="test splits to pool (default: the D4 rule, test + test2 if every included candidate "
                         "completed test2, else test); an explicit choice writes analysis_<splits>/")
    ap.add_argument("--strict-overflow", action="store_true",
                    help="sensitivity analysis without deviation D2: exclude candidates with any context overflow "
                         "(writes eligibility_strict.json and analysis_strict/)")
    ap.add_argument("--allow-uncommitted", action="store_true",
                    help="unit tests on pilot files only; never for the zoo test split")
    a = ap.parse_args(argv)
    root = Path(a.root)
    suffix = "_strict" if a.strict_overflow else ""
    elig_path = root / f"eligibility{suffix}.json"
    if a.stage == "eligibility":
        res = eligibility(root, a.valid_split, "test", strict=a.strict_overflow)
        elig_path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        for env, v in res["envs"].items():
            print(f"{env:30s} eligible={v['eligible']!s:5s} cands={len(v['candidates'])} best_use={v['best_use']} "
                  f"gain={v['swap_logger_over_zero']} S1={v['pick_S1_offline']} online={v['pick_online']}")
        print(f"included: {res['included']}\nwrote {elig_path}; commit it (git add -f) before the test stage")
        return
    if not a.allow_uncommitted:
        _require_committed(elig_path)
    included = json.loads(elig_path.read_text(encoding="utf-8"))["included"]
    if a.test_split is None:
        splits, why = primary_test_splits(root, included)
        name = f"analysis{suffix}"
    else:
        splits, why = a.test_split, "explicit (secondary)"
        name = f"analysis{suffix}_{'_'.join(splits)}"
    print(f"test splits: {splits} ({why})")
    res, tv, tt = test_stage(root, elig_path, a.valid_split, splits)
    res["test_splits_rule"] = why
    out_dir = root / name
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    tv.to_csv(out_dir / "tasks_valid.csv", index=False)
    tt.to_csv(out_dir / "tasks_test.csv", index=False)
    for env, r in res["envs"].items():
        if "Z1" in r:
            z = r["Z1"]
            print(f"{env:30s} eligible={r['eligible']!s:5s} excess={z['excess']:+.3f} p_holm={z.get('p_holm')} "
                  f"tau={r['Z2']['kendall_tau_offline_vs_online']:+.2f} kappa={r['Z3']['kappa']}")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
