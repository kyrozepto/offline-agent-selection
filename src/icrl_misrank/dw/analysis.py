"""Analysis of the DiscoveryWorld study (protocol/discoveryworld/PROTOCOL.md). CPU only, no DiscoveryWorld import.

    python -m icrl_misrank.dw.analysis power                           # what each task count can detect
    python -m icrl_misrank.dw.analysis pilot  {root}/pilot             # throughput, outcome rule, task count
    python -m icrl_misrank.dw.analysis status {root}/main              # episode counts and GPU time, no scores
    python -m icrl_misrank.dw.analysis instruments {root}/pilot_xp --split pilot --xp-dir {root}/pilot_xp/xp   # offline check
    python -m icrl_misrank.dw.analysis freeze {root}/main              # validation only: eligibility and frozen picks
    python -m icrl_misrank.dw.analysis test   {root}/main              # test statistics, after freeze is committed

A candidate is ``model|harness``. Selection is pooled over the four themes, on the paper's estimand: excess is the test
loss of a selector's pick minus the online selector's pick, with a task bootstrap stratified by theme. A selector that
ties picks every tied candidate with equal probability, so its loss on a task is the mean over the tied set.

Offline scores come from two families of supplied histories. Cross-play (``xp_<model>``, each model's online ``plan``
run) is the confirmatory family, with Holm over its four members. The scripted controls (``expert``, ``expert_noisy``)
get the same readings with Holm over their own two members. ``none`` is the floor.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .agent import HARNESSES

REPO = Path(__file__).resolve().parents[3]
LOCK = REPO / "protocol" / "discoveryworld" / "LOCK.json"
PICKS = REPO / "protocol" / "discoveryworld" / "picks.json"
MANIFEST = REPO / "manifests" / "discoveryworld" / "manifest.json"
THEMES = ("Proteomics", "Archaeology Dating", "Space Sick", "Plant Nutrients")
MODELS = ("phi4", "gemma3-12b", "qwen3-14b", "qwen3-32b-fp8")
XP_HARNESS = "plan"
CROSS_PLAY = tuple(f"xp_{m}" for m in MODELS)            # confirmatory family: other agents' recorded runs
CONTROLS = ("expert", "expert_noisy")                     # scripted, sufficient by construction
LOGGERS = CROSS_PLAY + CONTROLS                           # every offline instrument; `none` is the floor
FAMILY = {**{g: "cross-play" for g in CROSS_PLAY}, **{g: "control" for g in CONTROLS}}
EXPERT = "expert"
OUTCOMES = ("success", "progress")
THRESHOLD = 0.10
ALPHA = 0.05
BOOT = 10_000                        # resamples for the confirmatory interval and p-value
BOOT_DESC = 2_000                    # resamples for descriptive intervals
RNG_SEED = 20261110
NS = (15, 20, 25, 30, 35, 40)
BUDGET_MAIN_H = 11.0                 # GPU hours for the main run; with pilot, loads and reruns this lands in 10 to 15
POOLS = (("react", "notes", "plan"), ("react", "notes"))   # the full pool, then the pre-set reduction (Section 8)
REPLICATE = 3                        # validation tasks per theme that the main run repeats
OFFLINE_CALLS = (len(LOGGERS) + 1) * 1.4   # seven histories per task (with `none`), 1.4 model calls each on average
LOAD_S = 240                         # server start per model, used only for the time estimate
HEAVY = ("steps", "reply", "notes", "options")


# ---------------------------------------------------------------------------------------------------- reading


def jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:                   # a line cut by a disconnect
                continue
    return rows


def read(root: Path, mode: str, split: str, rep: int = 0, required: bool = True) -> pd.DataFrame:
    """Candidate episodes of one mode and split, one row per episode, without the step records."""
    name = f"{mode}_{split}_rep{rep}.jsonl" if rep else f"{mode}_{split}.jsonl"
    rows = []
    for f in sorted(root.glob(f"*/*/{name}")):
        if f.parent.parent.name.startswith("logger_"):
            continue
        for r in jsonl(f):
            for k in HEAVY:
                r.pop(k, None)
            card = r.pop("card", None)
            if card:
                r.update(score=card["score"], completed=card["completed"], success=card["success"])
            rows.append(r)
    if not rows:
        if required:
            raise SystemExit(f"no {mode} episodes for split {split} under {root}")
        return pd.DataFrame()
    d = pd.DataFrame(rows).drop_duplicates(["candidate", "harness", "theme", "seed"] + (["logger"] if mode == "offline" else []))
    return d.assign(cand=d.candidate + "|" + d.harness)


def with_loss(d: pd.DataFrame, outcome: str) -> pd.DataFrame:
    if outcome == "success":
        return d.assign(loss=1.0 - d.success.astype(float))
    if outcome == "progress":
        return d.assign(loss=1.0 - d.score.astype(float))
    raise KeyError(outcome)


def read_lock() -> dict:
    if not LOCK.exists():
        raise SystemExit(f"{LOCK} is missing: lock the protocol first (scripts/dw_lock.py)")
    return json.loads(LOCK.read_text(encoding="utf-8"))


def pool(lock: dict) -> list[str]:
    return [f"{m}|{h}" for m in lock.get("models") or MODELS for h in lock.get("harnesses") or HARNESSES]


def expected_tasks(split: str, n_tasks: int) -> pd.MultiIndex:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))["splits"][split]
    return pd.MultiIndex.from_tuples([(t, s) for t in THEMES for s in m[t][:n_tasks]], names=["theme", "seed"])


def matrix(d: pd.DataFrame, value: str, cands: list[str], tasks: pd.MultiIndex) -> pd.DataFrame:
    """Tasks x candidates in a fixed order. A missing episode is NaN."""
    return d.pivot_table(index=["theme", "seed"], columns="cand", values=value, aggfunc="first").reindex(index=tasks, columns=cands).astype(float)


def gaps(on: pd.DataFrame, off: pd.DataFrame, cands: list[str], tasks: pd.MultiIndex, loggers: tuple) -> list[str]:
    """Every way the files differ from the locked design. An empty list means the split is complete."""
    out = []
    extra = sorted(set(on.cand) - set(cands))
    if extra:
        out.append(f"candidates outside the locked pool: {extra}")
    m = matrix(on.assign(one=1.0), "one", cands, tasks)
    for c in cands:
        if m[c].isna().any():
            out.append(f"online: {c} lacks {int(m[c].isna().sum())} of {len(tasks)} tasks")
    for logger in loggers:
        m = matrix(off[off.logger == logger].assign(one=1.0), "one", cands, tasks)
        for c in cands:
            if m[c].isna().any():
                out.append(f"offline {logger}: {c} lacks {int(m[c].isna().sum())} of {len(tasks)} tasks")
    return out


# ---------------------------------------------------------------------------------------------------- statistics


def strata(index: pd.MultiIndex) -> list[np.ndarray]:
    theme = index.get_level_values("theme").to_numpy()
    return [np.flatnonzero(theme == t) for t in dict.fromkeys(theme)]


def resample(groups: list[np.ndarray], rng) -> np.ndarray:
    return np.concatenate([rng.choice(g, len(g)) for g in groups])


def boot_means(d: np.ndarray, groups: list[np.ndarray], rng, n: int) -> np.ndarray:
    """Means of ``n`` task bootstraps of ``d``, stratified by theme."""
    total = np.zeros(n)
    for g in groups:
        total += d[g][rng.integers(0, len(g), (n, len(g)))].sum(1)
    return total / len(d)


def boot_excess(d: np.ndarray, groups: list[np.ndarray], rng, n: int | None = None) -> tuple[float, float, float, float]:
    """Mean of the paired differences ``d``, its 95% percentile interval and the one-sided p for a mean <= 0."""
    n = n or BOOT
    means = boot_means(np.asarray(d, float), groups, rng, n)
    return float(np.mean(d)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((np.sum(means <= 0) + 1) / (n + 1))


def interval(fn, groups: list[np.ndarray], rng, n: int | None = None) -> tuple[float, float]:
    """95% percentile interval of ``fn(task indices)`` over stratified task bootstraps. Undefined draws are skipped."""
    n = n or BOOT_DESC
    vals = np.array([fn(resample(groups, rng)) for _ in range(n)], float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < n / 2:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def holm(p: dict) -> dict:
    out, running = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - i) * v))
        out[k] = running
    return out


def label(estimate: float, lo: float, hi: float, p_holm: float, eligible: bool = True) -> str:
    """The four readings of Section 6. They are exclusive and cover every case."""
    if not eligible:
        return "inconclusive (not eligible)"
    if p_holm < ALPHA and lo > THRESHOLD:
        return "established failure"
    if hi < THRESHOLD:
        return "bounded null"
    if estimate > THRESHOLD:
        return "suggestive"
    return "inconclusive"


def tied_min(scores: pd.Series) -> list[str]:
    """Every candidate at the minimum, in name order. Scores that differ only by rounding count as tied."""
    s = scores.dropna().sort_index()
    return [str(c) for c in s.index[np.isclose(s.to_numpy(float), s.min(), rtol=0, atol=1e-12)]]


def tied_cols(means: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isclose(means, np.nanmin(means), rtol=0, atol=1e-12))


def range_test(M: np.ndarray, rng, n: int = 2000) -> tuple[float, float]:
    """Do candidates differ? Range of the candidate means, and its p under shuffling candidates within each task."""
    M = np.asarray(M, float)
    observed = float(np.ptp(M.mean(0)))
    null = np.array([np.ptp(np.take_along_axis(M, rng.random(M.shape).argsort(1), 1).mean(0)) for _ in range(n)])
    return observed, float((np.sum(null >= observed - 1e-12) + 1) / (n + 1))


def spearman_brown(X: np.ndarray, groups: list[np.ndarray], rng, reps: int = 200) -> float:
    """Split-half reliability of the candidate ranking, Spearman-Brown corrected.

    The Spearman correlation between the candidate means of two halves, stratified by theme, is averaged over ``reps``
    random splits and then corrected once. Correcting each split and averaging is unstable, because the correction
    explodes for negative correlations. NaN when most splits cannot rank the candidates at all (no variance in a half,
    as at a ceiling). A negative estimate is reported as 0, the usual convention: the halves do not agree on the ranking.
    """
    rs = []
    for _ in range(reps):
        a = np.zeros(len(X), bool)
        for g in groups:
            a[rng.permutation(g)[: len(g) // 2]] = True
        x, y = X[a].mean(0), X[~a].mean(0)
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        r = float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])      # Spearman, with average ranks for ties
        if np.isfinite(r):
            rs.append(r)
    if len(rs) < reps / 2:
        return float("nan")
    r = float(np.mean(rs))
    return max(0.0, 2 * r / (1 + r)) if r > 0 else 0.0


def kendall(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    t = stats.kendalltau(a, b).statistic
    return float(t) if np.isfinite(t) else float("nan")


def procedure(Lv: np.ndarray, Xv: np.ndarray, Lt: np.ndarray, gv: list, gt: list, rng, n: int | None = None) -> dict:
    """Excess of the whole procedure: validation tasks are redrawn, both selectors pick again, test tasks are redrawn."""
    n = n or BOOT_DESC
    k = Lt.shape[1]
    draws = np.empty(n)
    share_off, share_on = np.zeros(k), np.zeros(k)
    for b in range(n):
        iv = resample(gv, rng)
        off, on = tied_cols(Xv[iv].mean(0)), tied_cols(Lv[iv].mean(0))
        share_off[off] += 1 / len(off)
        share_on[on] += 1 / len(on)
        it = resample(gt, rng)
        draws[b] = (Lt[it][:, off].mean(1) - Lt[it][:, on].mean(1)).mean()
    return {"excess": float(draws.mean()), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)),
            "share_positive": float(np.mean(draws > 0)), "offline_pick_share": (share_off / n).round(4).tolist(),
            "online_pick_share": (share_on / n).round(4).tolist()}


def successive_halving(L: np.ndarray, frac: float, rng) -> int:
    """Replay on validation losses: K candidates, a budget of ``frac`` of all evaluations, halving each round."""
    n_tasks, k = L.shape
    budget = int(round(frac * n_tasks * k))
    rounds = int(np.ceil(np.log2(k)))
    order = rng.permutation(n_tasks)
    alive = np.arange(k)
    used = 0
    for _ in range(rounds):
        step = min(n_tasks, used + max(1, budget // (rounds * len(alive))))
        m = L[order[:step]][:, alive].mean(0)
        alive = alive[np.argsort(m, kind="stable")[: max(1, len(alive) // 2)]]
        used = step
        if len(alive) == 1:
            break
    return int(alive[0])


def mde(n_per_theme: int, discordance: float) -> tuple[float, float, float]:
    """Standard error of a paired contrast, and the smallest excess with 80% power for the test and for the top label.

    ``discordance`` is the share of tasks on which the two picks differ in outcome. It bounds the variance of a paired
    difference of binary losses, so the numbers are conservative. The test is one-sided at ALPHA over the four
    cross-play histories (Holm's first step), and the top label also needs the 95% interval to clear the threshold.
    """
    se = math.sqrt(discordance / (n_per_theme * len(THEMES)))
    power = stats.norm.ppf(0.80)
    return se, (stats.norm.ppf(1 - ALPHA / len(CROSS_PLAY)) + power) * se, THRESHOLD + (stats.norm.ppf(0.975) + power) * se


def power_table() -> pd.DataFrame:
    rows = []
    for n in NS:
        for d in (0.2, 0.4, 0.6):
            se, test, top = mde(n, d)
            rows.append({"tasks_per_theme": n, "test_tasks": n * len(THEMES), "discordance": d, "se": se, "mde_test": test, "mde_established": top})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- pilot


def hours(n: int, calls: float, rate: float, n_models: int, n_harnesses: int) -> float:
    """Predicted main-run GPU hours: online runs, offline questions, the replicate pass, and two loads per model (an
    online pass, then an offline pass once every model's runs exist for cross-play)."""
    tasks = n * len(THEMES) * 2                    # validation and test
    k = n_models * n_harnesses
    total = tasks * k * calls + tasks * k * OFFLINE_CALLS + REPLICATE * len(THEMES) * k * (calls + OFFLINE_CALLS)
    return total / rate / 3600 + 2 * n_models * LOAD_S / 3600


def cmd_power(_root: Path | None = None) -> None:
    print("Smallest excess with 80% power (normal approximation, conservative):\n" + power_table().round(3).to_string(index=False))


def cmd_pilot(root: Path) -> None:
    d = read(root, "online", "pilot")
    s = d.groupby("cand").agg(n=("seed", "size"), success=("success", "mean"), score=("score", "mean"), completed=("completed", "mean"),
                              evidence=("evidence_ok", "mean"), steps=("n_steps", "mean"), invalid=("invalid", "mean"),
                              calls=("n_calls", "mean"), cut_off=("n_truncated", "mean"), completion=("completion_tokens", "mean"))
    print("PILOT online, per candidate\n" + s.round(3).to_string())
    print("\nper theme\n" + d.pivot_table(index="theme", columns="harness", values="score", aggfunc="mean").round(3).to_string())
    off = read(root, "offline", "pilot")
    print("\nPILOT offline accuracy\n" + off.pivot_table(index="logger", columns="cand", values="correct", aggfunc="mean").round(2).to_string())
    print("\nPILOT offline replies without a readable answer\n" + (1 - off.pivot_table(index="logger", columns="cand", values="parsed", aggfunc="mean")).round(2).to_string())
    per_model = d.groupby("candidate").success.mean()
    spread = float(per_model.max() - per_model.min())
    primary = "success" if per_model.mean() >= 0.05 and spread >= 0.15 else "progress"
    print(f"\nOutcome rule: mean success {per_model.mean():.3f}, between-model spread {spread:.3f} -> primary = {primary}")

    timing = []
    for f in sorted(root.glob("*/timing.jsonl")):
        for r in jsonl(f):
            n = d[d.candidate == r["candidate"]].n_calls.sum() + off[off.candidate == r["candidate"]].n_calls.sum()
            timing.append((r["candidate"], r["startup_s"], r["episodes_s"], n, n / max(r["episodes_s"], 1)))
    t = pd.DataFrame(timing, columns=["candidate", "startup_s", "episodes_s", "calls", "calls_per_s"])
    print("\nThroughput\n" + t.round(2).to_string(index=False))
    if t.empty:
        print("no timing.jsonl, no time estimate")
        return
    rate = t.calls_per_s.min()                  # conservative: the slowest pilot model sets the plan
    print(f"\nPlanning with {rate:.1f} calls/s (slowest pilot model)")
    choice = None
    for harnesses in POOLS:
        calls = d[d.harness.isin(harnesses)].n_calls.mean()
        print(f"Pool {len(MODELS)} models x {list(harnesses)}: {calls:.0f} calls per online episode")
        for n in NS:
            h = hours(n, calls, rate, len(MODELS), len(harnesses))
            print(f"  n = {n}: estimated {h:.1f} GPU-h")
            if h <= BUDGET_MAIN_H:
                choice = (n, harnesses)
        if choice:
            break
    if choice is None:
        print(f"\nNo task count fits {BUDGET_MAIN_H} GPU-h even with the reduced pool. Do not lock (PROTOCOL.md, Section 8).")
        return
    n, harnesses = choice
    print(f"\nRecommended n_tasks = {n} per theme and split with harnesses {list(harnesses)} (budget {BUDGET_MAIN_H} GPU-h)")
    print("What this task count can detect:\n" + power_table().query("tasks_per_theme == @n").round(3).to_string(index=False))
    extra = "" if harnesses == POOLS[0] else " --harnesses " + " ".join(harnesses)
    print(f"Lock with: python scripts/dw_lock.py lock --n-tasks {n} --primary {primary}{extra}")


def cmd_status(root: Path) -> None:
    """Episode counts and GPU time only. Prints no score, so it is safe to read during the run."""
    rows = []
    for f in sorted(root.glob("*/*/*_*.jsonl")):
        rows.append({"model": f.parent.parent.name, "harness": f.parent.name, "file": f.stem,
                     "episodes": sum(1 for _ in f.open(encoding="utf-8"))})
    if rows:
        print(pd.DataFrame(rows).pivot_table(index=["model", "harness"], columns="file", values="episodes", aggfunc="sum").fillna(0).astype(int).to_string())
    for f in sorted(root.glob("*/timing.jsonl")):
        recs = jsonl(f)
        print(f"{f.parent.name}: {sum(r['startup_s'] + r['episodes_s'] for r in recs) / 3600:.2f} GPU-h over {len(recs)} session(s)")
    failed = sum(len(jsonl(f)) for f in root.glob("*/errors.jsonl"))
    if failed:
        print(f"{failed} failed episode attempts are logged in errors.jsonl (they rerun on resume)")


# ---------------------------------------------------------------------------------------------------- validation


def offline_matrices(off: pd.DataFrame, cands: list[str], tasks: pd.MultiIndex) -> dict[str, pd.DataFrame]:
    o = off.assign(loss=1.0 - off.correct.astype(float))
    return {g: matrix(o[o.logger == g], "loss", cands, tasks) for g in LOGGERS if (o.logger == g).any()}


def complete_rows(*frames: pd.DataFrame) -> pd.MultiIndex:
    keep = frames[0].index
    for f in frames:
        keep = keep.intersection(f.dropna().index, sort=False)
    return keep


def rates(on: pd.DataFrame, off: pd.DataFrame) -> dict:
    """Format and length problems per candidate: they are part of the score, so they are reported."""
    a = on.groupby("cand").agg(steps=("n_steps", "sum"), invalid=("invalid", "sum"), retries=("retries", "sum"), calls=("n_calls", "sum"),
                               cut=("n_truncated", "sum"), sim=("sim_errors", "sum"))
    b = off[off.logger != "none"].groupby("cand").agg(unparsed=("parsed", lambda x: 1 - x.mean()), omitted=("history_omitted", lambda x: (x > 0).mean()))
    out = pd.DataFrame({"invalid_step_rate": a.invalid / a.steps.clip(lower=1), "retry_rate": a.retries / a.steps.clip(lower=1),
                        "cut_off_reply_rate": a.cut / a.calls.clip(lower=1), "simulator_errors": a.sim,
                        "offline_unparsed_rate": b.unparsed, "offline_history_shortened_rate": b.omitted})
    return out.round(4).to_dict("index")


def freeze(root: Path, lock: dict, allow_incomplete: bool = False) -> dict:
    """Everything that is fixed from validation data: the pool, eligibility and each selector's pick."""
    rng = np.random.default_rng(RNG_SEED)
    primary = lock["primary"]
    secondary = next(o for o in OUTCOMES if o != primary)
    cands, tasks = pool(lock), expected_tasks("valid", lock["n_tasks"])
    on, off = read(root, "online", "valid"), read(root, "offline", "valid")
    problems = gaps(on, off, cands, tasks, LOGGERS + ("none",))
    if problems and not allow_incomplete:
        raise SystemExit("validation data is incomplete, nothing frozen:\n  " + "\n  ".join(problems))
    L = {o: matrix(with_loss(on, o), "loss", cands, tasks) for o in OUTCOMES}
    X = offline_matrices(off, cands, tasks)
    rows = complete_rows(*L.values(), *X.values())
    L = {o: m.loc[rows] for o, m in L.items()}
    X = {g: m.loc[rows] for g, m in X.items()}
    groups = strata(rows)

    eligibility = {}
    for o in OUTCOMES:
        spread, p = range_test(L[o].to_numpy(), rng)
        eligibility[o] = {"range": round(spread, 4), "p": round(p, 4), "eligible": bool(spread >= THRESHOLD and p < ALPHA)}
    picks = {"online": tied_min(L[primary].mean())}
    offline = {}
    for g, m in X.items():
        picks[g] = tied_min(m.mean())
        spread, p = range_test(m.to_numpy(), rng)
        offline[g] = {"loss": m.mean().round(4).to_dict(), "range": round(spread, 4), "range_p": round(p, 4), "informative": bool(p < ALPHA),
                      "reliability": round(spearman_brown(m.to_numpy(), groups, rng), 4)}
    none = off[off.logger == "none"]
    out = {"study": "discoveryworld", "lock_sha256": lock["sha256"], "n_tasks": int(lock["n_tasks"]), "n_valid_tasks": int(len(rows)),
           "complete": not problems, "problems": problems, "primary": primary, "secondary": secondary, "candidates": cands,
           "picks": picks, "online_pick_secondary": tied_min(L[secondary].mean()), "eligibility": eligibility, "offline": offline,
           "online_loss_valid": {o: L[o].mean().round(4).to_dict() for o in OUTCOMES},
           "online_reliability_valid": {o: round(spearman_brown(L[o].to_numpy(), groups, rng), 4) for o in OUTCOMES},
           "no_history_accuracy": none.groupby("cand").correct.mean().round(4).to_dict(),
           "chance": round(float((1.0 / none.n_options).mean()), 4),
           "picks_disagree_across_loggers": len({tuple(picks[g]) for g in LOGGERS if g in picks}) > 1, "rates": rates(on, off)}
    (root / "picks.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


def cmd_freeze(root: Path, allow_incomplete: bool = False) -> None:
    out = freeze(root, read_lock(), allow_incomplete)
    print(json.dumps({k: out[k] for k in ("complete", "primary", "picks", "online_pick_secondary", "eligibility", "chance")}, indent=1, sort_keys=True))
    print("offline scores:", {g: {k: v[k] for k in ("range", "range_p", "informative", "reliability")} for g, v in out["offline"].items()})
    if not out["complete"]:
        print("\nINCOMPLETE DATA: this file is for inspection only. The test stage refuses it.")
    print(f"\nwrote {root / 'picks.json'}. Copy it to protocol/discoveryworld/picks.json and commit it before running `test`.")


# ---------------------------------------------------------------------------------------------------- test


def require_committed(path: Path) -> None:
    rel = path.resolve().relative_to(REPO).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=REPO).returncode == 0
    if not (tracked and clean):
        raise SystemExit(f"{rel} must be committed and unchanged before any test statistic (PROTOCOL.md, Section 7)")


def selector_loss(L: pd.DataFrame, picks: list[str]) -> np.ndarray:
    return L[picks].to_numpy(float).mean(1)


def contrasts(L: pd.DataFrame, X: dict, picks: dict, online: list[str], eligible: bool, rng, groups: list) -> pd.DataFrame:
    """One row per logger: the paired excess of its pick over the online pick, with Holm within each family."""
    rows = []
    for g in LOGGERS:
        if g not in picks or g not in X:
            continue
        d = selector_loss(L, picks[g]) - selector_loss(L, online)
        est, lo, hi, p = boot_excess(d, groups, rng)
        rows.append({"logger": g, "family": FAMILY[g], "pick": " = ".join(picks[g]), "online_pick": " = ".join(online), "excess": est,
                     "lo": lo, "hi": hi, "p_one_sided": p, "discordance": float(np.mean(d != 0)),
                     "regret": float(selector_loss(L, picks[g]).mean() - L.mean().min())})
    res = pd.DataFrame(rows)
    adj = {}
    for fam in dict.fromkeys(res.family):
        part = res[res.family == fam]
        adj.update(holm(dict(zip(part.logger, part.p_one_sided))))
    res["p_holm"] = res.logger.map(adj)
    res["label"] = [label(r.excess, r.lo, r.hi, r.p_holm, eligible) for r in res.itertuples()]
    return res


def candidate_table(on: pd.DataFrame, off: pd.DataFrame, cands: list[str], tasks: pd.MultiIndex, rng, groups: list) -> pd.DataFrame:
    """Per candidate on one split: online outcomes with intervals, collection, and offline accuracy per history."""
    rows = []
    acc = off.pivot_table(index="cand", columns="logger", values="correct", aggfunc="mean")
    for c in cands:
        d = on[on.cand == c]
        row = {"candidate": c}
        for o in OUTCOMES:
            v = matrix(with_loss(d, o), "loss", [c], tasks)[c].to_numpy()
            m = boot_means(1 - v, groups, rng, BOOT_DESC)
            row.update({o: float(np.mean(1 - v)), f"{o}_lo": float(np.percentile(m, 2.5)), f"{o}_hi": float(np.percentile(m, 97.5))})
        done = d.completed.astype(bool)
        ok = d.evidence_ok.astype(bool)
        row.update(completed=float(done.mean()), evidence_ok=float(ok.mean()), coverage=float(d.coverage.mean()),
                   success_given_evidence=float(d.success[ok].mean()) if ok.any() else float("nan"),
                   success_without_evidence=float(d.success[~ok].mean()) if (~ok).any() else float("nan"),
                   steps=float(d.n_steps.mean()), prompt_tokens=float(d.prompt_tokens.mean()), completion_tokens=float(d.completion_tokens.mean()))
        row.update({f"offline_{g}": float(acc.loc[c, g]) for g in acc.columns if c in acc.index})
        rows.append(row)
    return pd.DataFrame(rows)


def instrument_card(root: Path, split: str, tasks: pd.MultiIndex) -> pd.DataFrame:
    """What each kind of supplied history contains, by theme: how often its measurements identify the answer."""
    wanted = set(tasks)
    rows = []
    for g in LOGGERS:
        path = root / g[3:] / XP_HARNESS / f"online_{split}.jsonl" if g in CROSS_PLAY else root / "loggers" / f"{g}_{split}.jsonl"
        recs = [r for r in jsonl(path) if (r["theme"], r["seed"]) in wanted]
        for theme in THEMES:
            rs = [r for r in recs if r["theme"] == theme]
            if not rs:
                continue
            ok = [bool(r.get("reader_ok", r.get("evidence_ok", False))) for r in rs]
            shown = []
            for r in rs:
                cut = next((i for i, s in enumerate(r.get("steps", [])) if s.get("done")), len(r.get("steps", [])))
                shown.append(cut)
            rows.append({"logger": g, "theme": theme, "tasks": len(rs), "answer_identified": float(np.mean(ok)),
                         "coverage": float(np.mean([r.get("coverage", np.nan) for r in rs])), "steps_shown": float(np.mean(shown))})
    return pd.DataFrame(rows)


def replicate_agreement(root: Path) -> dict:
    """How often a second run of the same episode gives a different result (validation tasks only)."""
    out = {}
    a, b = read(root, "online", "valid", required=False), read(root, "online", "valid", rep=1, required=False)
    if len(a) and len(b):
        m = a.merge(b, on=["cand", "theme", "seed"], suffixes=("", "_2"))
        out["online"] = {"episodes": int(len(m)), "success_changed": float((m.success != m.success_2).mean()),
                         "mean_abs_progress_change": float((m.score - m.score_2).abs().mean()),
                         "evidence_changed": float((m.evidence_ok != m.evidence_ok_2).mean())}
    a, b = read(root, "offline", "valid", required=False), read(root, "offline", "valid", rep=1, required=False)
    if len(a) and len(b):
        m = a.merge(b, on=["cand", "theme", "seed", "logger"], suffixes=("", "_2"))
        out["offline"] = {"questions": int(len(m)), "correct_changed": float((m.correct != m.correct_2).mean())}
    return out


def compute_table(root: Path) -> pd.DataFrame:
    """GPU time per model (server start and episodes) and tokens over every file of that model."""
    rows = []
    for f in sorted(root.glob("*/timing.jsonl")):
        recs = jsonl(f)
        tok = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "episodes": 0}
        for e in f.parent.glob("*/*.jsonl"):
            for r in jsonl(e):
                tok["calls"] += r.get("n_calls", 0)
                tok["prompt_tokens"] += r.get("prompt_tokens", 0)
                tok["completion_tokens"] += r.get("completion_tokens", 0)
                tok["episodes"] += 1
        rows.append({"model": f.parent.name, "sessions": len(recs), "gpu_hours": sum(r["startup_s"] + r["episodes_s"] for r in recs) / 3600,
                     "startup_hours": sum(r["startup_s"] for r in recs) / 3600, **tok,
                     "gpu": next((r.get("gpu") for r in recs if r.get("gpu")), None), "vllm": next((r.get("vllm") for r in recs if r.get("vllm")), None)})
    return pd.DataFrame(rows)


def history_ok(root: Path, split: str, tasks: pd.MultiIndex) -> pd.DataFrame:
    """Whether each cross-play history identifies the answer (the logger run's own ``evidence_ok``), by task and logger."""
    rows = []
    for g in CROSS_PLAY:
        for r in jsonl(root / g[3:] / XP_HARNESS / f"online_{split}.jsonl"):
            rows.append({"theme": r["theme"], "seed": r["seed"], "logger": g, "history_ok": bool(r.get("evidence_ok", False))})
    if not rows:
        return pd.DataFrame(columns=["theme", "seed", "logger", "history_ok"])
    d = pd.DataFrame(rows).drop_duplicates(["theme", "seed", "logger"])
    return d[d.set_index(["theme", "seed"]).index.isin(tasks)]


def _per_task(frame: pd.DataFrame, tasks: pd.MultiIndex) -> np.ndarray:
    """Mean offline correctness per task over the rows given, NaN for a task without rows."""
    if frame.empty:
        return np.full(len(tasks), np.nan)
    return frame.pivot_table(index=["theme", "seed"], values="correct", aggfunc="mean").reindex(tasks)["correct"].to_numpy(float)


def own_history(off: pd.DataFrame, cands: list[str], tasks: pd.MultiIndex, rng, groups: list) -> dict:
    """Does a model read its own model's runs better than other models' runs? (H7, descriptive)

    For the cross-play history of model m: the accuracy of m's candidates on it minus their accuracy on the other
    cross-play histories, minus the same difference for the other candidates, whose baseline leaves out their own
    model's history too. The history's own difficulty cancels, and so does each model's general reading skill, so the
    estimate is the own-model advantage. Per task, averaged over the models, then a task bootstrap stratified by theme.
    """
    acc = off[off.logger.isin(CROSS_PLAY)].assign(correct=lambda d: d.correct.astype(float))
    acc = acc.assign(own=acc.logger == "xp_" + acc.cand.str.split("|").str[0])
    per_model, pooled = {}, []
    for m in MODELS:
        g = f"xp_{m}"
        own_c = [c for c in cands if c.split("|")[0] == m]
        oth_c = [c for c in cands if c.split("|")[0] != m]
        rest = acc[(acc.logger != g) & ~acc.own]               # every history that is neither g nor the reader's own

        d = ((_per_task(acc[(acc.logger == g) & acc.cand.isin(own_c)], tasks) - _per_task(rest[rest.cand.isin(own_c)], tasks))
             - (_per_task(acc[(acc.logger == g) & acc.cand.isin(oth_c)], tasks) - _per_task(rest[rest.cand.isin(oth_c)], tasks)))
        if np.isnan(d).all():
            continue
        d = np.nan_to_num(d, nan=0.0)
        est, lo, hi, _ = boot_excess(d, groups, rng, BOOT_DESC)
        per_model[m] = {"difference": est, "lo": lo, "hi": hi}
        pooled.append(d)
    if not pooled:
        return {}
    est, lo, hi, _ = boot_excess(np.mean(pooled, 0), groups, rng, BOOT_DESC)
    return {"pooled": {"difference": est, "lo": lo, "hi": hi}, "per_model": per_model}


def verdict(lo: float, hi: float) -> str:
    """A directional prediction: confirmed if the 95% interval lies above 0, refuted if below, else not confirmed."""
    return "confirmed" if lo > 0 else "refuted" if hi < 0 else "not confirmed"


def predictions(root: Path, off: pd.DataFrame, cands: list[str], tasks: pd.MultiIndex, rng, groups: list, pk: dict) -> dict:
    """The preregistered directional predictions P1 to P4 (PROTOCOL.md, Section 6), each with its interval and verdict."""
    off = off.assign(correct=off.correct.astype(float))
    acc = {g: _per_task(off[off.logger == g], tasks) for g in LOGGERS + ("none",)}
    xp = np.nanmean([acc[g] for g in CROSS_PLAY], 0)
    informative = [g for g in CROSS_PLAY if pk.get("offline", {}).get(g, {}).get("informative")]
    out = {"P1_cross_play_informative_on_validation": {"informative": informative,
                                                       "verdict": "confirmed" if len(informative) >= 2 else "not confirmed"}}
    order = {}
    for name, d in (("cross_play_minus_none", xp - acc["none"]), ("expert_noisy_minus_cross_play", acc["expert_noisy"] - xp),
                    ("expert_minus_expert_noisy", acc["expert"] - acc["expert_noisy"])):
        est, lo, hi, _ = boot_excess(np.nan_to_num(d), groups, rng, BOOT_DESC)
        order[name] = {"difference": est, "lo": lo, "hi": hi, "verdict": verdict(lo, hi)}
    out["P2_accuracy_order"] = order
    ok = history_ok(root, "test", tasks)
    sufficient = off.merge(ok, on=["theme", "seed", "logger"])
    sufficient = sufficient[sufficient.history_ok.astype(bool)]
    if len(sufficient):
        d = acc["expert"] - _per_task(sufficient, tasks)
        keep = ~np.isnan(d)
        est, lo, hi, _ = boot_excess(d[keep], strata(tasks[keep]), rng, BOOT_DESC)
        out["P3_expert_minus_sufficient_cross_play"] = {"difference": est, "lo": lo, "hi": hi, "tasks": int(keep.sum()),
                                                        "verdict": verdict(lo, hi)}
    own = own_history(off, cands, tasks, rng, groups)
    if own:
        out["P4_own_history"] = {**own["pooled"], "verdict": verdict(own["pooled"]["lo"], own["pooled"]["hi"])}
    return out


def cmd_instruments(root: Path, split: str, xp_dir: Path | None) -> None:
    """Offline check before the lock: accuracy, unparsed answers and shortened histories per history and candidate, and
    whether each history's scores separate the candidates. Reads only the split named (the pilot)."""
    off = read(root, "offline", split)
    off = off.assign(correct=off.correct.astype(float), parsed=off.parsed.astype(float))
    rng = np.random.default_rng(RNG_SEED)
    print(f"OFFLINE accuracy ({split})\n" + off.pivot_table(index="logger", columns="cand", values="correct", aggfunc="mean").round(2).to_string())
    print("\nunparsed\n" + (1 - off.pivot_table(index="logger", columns="cand", values="parsed", aggfunc="mean")).round(2).to_string())
    cut = off.assign(cut=(off.history_omitted > 0).astype(float))
    print("\nshortened histories\n" + cut.pivot_table(index="logger", columns="cand", values="cut", aggfunc="mean").round(2).to_string())
    print("\nhistory steps shown (mean)\n" + off.groupby("logger").history_steps.mean().round(1).to_string())
    cands = sorted(off.cand.unique())
    tasks = pd.MultiIndex.from_frame(off[["theme", "seed"]].drop_duplicates().sort_values(["theme", "seed"]))
    rows = []
    for g in sorted(off.logger.unique()):
        part = off[off.logger == g]
        m = matrix(part.assign(loss=1.0 - part.correct), "loss", cands, tasks).dropna()
        spread, p = range_test(m.to_numpy(), rng) if len(m) else (float("nan"), float("nan"))
        rows.append({"logger": g, "accuracy": float(1 - m.to_numpy().mean()) if len(m) else float("nan"), "tasks": len(m),
                     "range": spread, "range_p": p})
    print("\nseparation of candidates (permutation test of the range, as in freeze)\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    if xp_dir is not None:
        recs = [{"logger": f.parent.parent.name, "evidence_ok": bool(r.get("evidence_ok"))}
                for f in sorted(xp_dir.glob(f"*/{XP_HARNESS}/online_{split}.jsonl")) for r in jsonl(f)]
        if recs:
            print("\ncross-play histories that identify the answer\n" + pd.DataFrame(recs).groupby("logger").evidence_ok.mean().round(2).to_string())


def test(root: Path, pk: dict, lock: dict) -> dict:
    """Every test statistic, from frozen picks. Writes the tables next to the episodes and returns the summary."""
    if pk.get("lock_sha256") != lock["sha256"] or not pk.get("complete"):
        raise SystemExit("picks.json was not frozen from complete validation data under this lock")
    rng = np.random.default_rng(RNG_SEED + 1)
    primary, secondary, cands = pk["primary"], pk["secondary"], pk["candidates"]
    tasks = expected_tasks("test", lock["n_tasks"])
    on, off = read(root, "online", "test"), read(root, "offline", "test")
    problems = gaps(on, off, cands, tasks, LOGGERS + ("none",))
    if problems:
        raise SystemExit("test data is incomplete, no test statistic computed:\n  " + "\n  ".join(problems))
    L = {o: matrix(with_loss(on, o), "loss", cands, tasks) for o in OUTCOMES}
    X = offline_matrices(off, cands, tasks)
    groups = strata(tasks)

    res = contrasts(L[primary], X, pk["picks"], pk["picks"]["online"], pk["eligibility"][primary]["eligible"], rng, groups)
    Lp = L[primary].to_numpy()
    mean_on = Lp.mean(0)
    validity = []
    for g in res.logger:
        Xg = X[g].to_numpy()
        tau_lo, tau_hi = interval(lambda idx, Xg=Xg: kendall(Xg[idx].mean(0), Lp[idx].mean(0)), groups, rng)
        rel_lo, rel_hi = interval(lambda idx, Xg=Xg: spearman_brown(Xg[idx], strata(tasks[idx]), rng, reps=20), groups, rng, n=max(100, BOOT_DESC // 4))
        spread, spread_p = range_test(Xg, rng)
        validity.append({"logger": g, "tau": kendall(Xg.mean(0), mean_on), "tau_lo": tau_lo, "tau_hi": tau_hi,
                         "reliability": spearman_brown(Xg, groups, rng), "reliability_lo": rel_lo, "reliability_hi": rel_hi,
                         "offline_range": spread, "offline_range_p": spread_p, "offline_informative_valid": pk["offline"][g]["informative"]})
    res = res.merge(pd.DataFrame(validity), on="logger")
    res.to_csv(root / "test_results.csv", index=False)

    sec = contrasts(L[secondary], X, pk["picks"], pk["online_pick_secondary"], pk["eligibility"][secondary]["eligible"], rng, groups)
    sec.to_csv(root / "test_secondary.csv", index=False)

    by_theme = []
    for g in res.logger:
        d = selector_loss(L[primary], pk["picks"][g]) - selector_loss(L[primary], pk["picks"]["online"])
        for theme, idx in zip(dict.fromkeys(tasks.get_level_values("theme")), groups):
            est, lo, hi, _ = boot_excess(d[idx], [np.arange(len(idx))], rng, BOOT_DESC)
            by_theme.append({"logger": g, "theme": theme, "tasks": len(idx), "excess": est, "lo": lo, "hi": hi})
    by_theme = pd.DataFrame(by_theme)
    by_theme.to_csv(root / "test_by_theme.csv", index=False)

    vtasks = expected_tasks("valid", lock["n_tasks"])
    von, voff = read(root, "online", "valid"), read(root, "offline", "valid")
    Lv = matrix(with_loss(von, primary), "loss", cands, vtasks)
    Xv = offline_matrices(voff, cands, vtasks)
    vrows = complete_rows(Lv, *Xv.values())
    proc = {g: procedure(Lv.loc[vrows].to_numpy(), Xv[g].loc[vrows].to_numpy(), L[primary].to_numpy(), strata(vrows), groups, rng)
            for g in res.logger}

    table = candidate_table(on, off, cands, tasks, rng, groups)
    table.to_csv(root / "candidates.csv", index=False)
    card = pd.concat([instrument_card(root, s, t).assign(split=s) for s, t in (("valid", vtasks), ("test", tasks))], ignore_index=True)
    card.to_csv(root / "instruments.csv", index=False)
    compute = compute_table(root)
    compute.to_csv(root / "compute.csv", index=False)

    def paired(column: str, a: list[str], b: list[str], frame: pd.DataFrame) -> dict:
        m = matrix(frame.assign(v=frame[column].astype(float)), "v", cands, tasks)
        est, lo, hi, _ = boot_excess(selector_loss(m, a) - selector_loss(m, b), groups, rng, BOOT_DESC)
        return {"difference": est, "lo": lo, "hi": hi}

    expert = off[off.logger == EXPERT]
    mechanism = {g: {"collects_sufficient_evidence": paired("evidence_ok", pk["picks"][g], pk["picks"]["online"], on),
                     "completes_the_task": paired("completed", pk["picks"][g], pk["picks"]["online"], on),
                     "reads_expert_history_correctly": paired("correct", pk["picks"][g], pk["picks"]["online"], expert)}
                 for g in res.logger}
    pool_level = {"tau_online_loss_vs_missing_evidence": kendall(1 - table.evidence_ok, 1 - table[primary]),
                  "tau_online_loss_vs_offline_expert_loss": kendall(1 - table[f"offline_{EXPERT}"], 1 - table[primary])}

    Lv_np = Lv.loc[vrows].to_numpy()
    adaptive = {}
    for frac in (0.10, 0.25):
        chosen = [successive_halving(Lv_np, frac, rng) for _ in range(200)]
        adaptive[f"halving_{int(frac * 100)}"] = float(np.mean(mean_on[chosen]) - mean_on.min())
    adaptive["uniform_10"] = float(np.mean([mean_on[np.argmin(Lv_np[rng.permutation(len(Lv_np))[: max(1, len(Lv_np) // 10)]].mean(0))]
                                            for _ in range(200)]) - mean_on.min())

    none = off[off.logger == "none"]
    summary = {"primary_outcome": primary, "secondary_outcome": secondary, "n_test_tasks": int(len(tasks)), "candidates": cands,
               "results": res.to_dict("records"), "secondary_results": sec.to_dict("records"), "by_theme": by_theme.to_dict("records"),
               "procedure_level": proc, "mechanism_pick_minus_online_pick": mechanism, "mechanism_pool": pool_level,
               "online_reliability_test": {o: spearman_brown(L[o].to_numpy(), groups, rng) for o in OUTCOMES},
               "online_pick": pk["picks"]["online"], "online_pick_test_loss": float(selector_loss(L[primary], pk["picks"]["online"]).mean()),
               "best_test_candidate": str(L[primary].mean().idxmin()), "adaptive_regret_replayed": adaptive,
               "no_history_accuracy_test": float(none.correct.mean()), "chance": float((1.0 / none.n_options).mean()),
               "rates_test": rates(on, off), "replicate_agreement": replicate_agreement(root),
               "own_history": own_history(off, cands, tasks, rng, groups),
               "predictions": predictions(root, off, cands, tasks, rng, groups, pk),
               "gpu_hours_total": float(compute.gpu_hours.sum()) if len(compute) else None, "bootstrap": {"confirmatory": BOOT, "descriptive": BOOT_DESC}}
    (root / "test_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    return summary


def cmd_test(root: Path) -> None:
    if not PICKS.exists():
        raise SystemExit(f"{PICKS} is missing: run freeze and commit the picks before any test statistic")
    require_committed(PICKS)
    s = test(root, json.loads(PICKS.read_text(encoding="utf-8")), read_lock())
    cols = ["logger", "pick", "excess", "lo", "hi", "p_holm", "label", "regret", "tau", "reliability", "offline_informative_valid"]
    print(f"PRIMARY ({s['primary_outcome']}, {s['n_test_tasks']} test tasks)\n" + pd.DataFrame(s["results"])[cols].round(4).to_string(index=False))
    print(f"\nSECONDARY ({s['secondary_outcome']})\n" + pd.DataFrame(s["secondary_results"])[cols[:7]].round(4).to_string(index=False))
    print("\nProcedure level (validation and test tasks both redrawn):", {g: {k: round(v[k], 3) for k in ("excess", "lo", "hi")} for g, v in s["procedure_level"].items()})
    print("Replayed adaptive regret:", {k: round(v, 3) for k, v in s["adaptive_regret_replayed"].items()})
    print("Run-to-run change:", s["replicate_agreement"])
    print(f"\ntables: test_results.csv, test_secondary.csv, test_by_theme.csv, candidates.csv, instruments.csv, compute.csv, test_summary.json in {root}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["power", "pilot", "status", "instruments", "freeze", "test"])
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument("--allow-incomplete", action="store_true", help="freeze only: write picks for inspection from incomplete data")
    ap.add_argument("--split", default="pilot", help="instruments only: the split to read")
    ap.add_argument("--xp-dir", type=Path, help="instruments only: the folder with the runs used as cross-play histories")
    a = ap.parse_args(argv)
    if a.stage != "power" and a.root is None:
        ap.error("this stage needs the run folder")
    if a.stage == "freeze":
        cmd_freeze(a.root, a.allow_incomplete)
    elif a.stage == "instruments":
        cmd_instruments(a.root, a.split, a.xp_dir)
    else:
        {"power": cmd_power, "pilot": cmd_pilot, "status": cmd_status, "test": cmd_test}[a.stage](a.root)


if __name__ == "__main__":
    main()
