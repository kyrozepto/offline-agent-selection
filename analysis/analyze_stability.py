"""Top-1 pick stability and a coupling certificate for offline selection (exploratory, post hoc, CPU only).
2026-11-18 review response. No model is run. Metrics were fixed in this docstring before any output was read.

1. Pick stability (review point "reliable is measured in a way that does not fit selection").
   For one group with offline validation matrix X, online validation matrix Lv (tasks x K) and test matrix Lt, draw
   B = 2000 bootstrap resamples of the validation tasks (stratified by regime or theme, as in analyze_abstention.py)
   and redo both picks on each draw.
     rel_rank      split-half rank reliability as in the paper (Spearman between candidate means on two random
                   stratified halves, Spearman-Brown corrected, mean over 200 splits)
     top1_off      share of draws whose offline pick equals the full-sample offline pick
     top1_on       the same for the online selector
     top3_off      share of draws whose offline pick lies in the full-sample offline top 3
     fail_off      share of draws in which the procedure fails, test loss of the draw's offline pick minus that of
                   the draw's online pick >= 0.10 (the paper's threshold, in the setting's own loss units)
     pick_set      candidates picked offline in at least 5% of draws, with their shares
   A low top1_off with a high fail_off means the pick is unstable but the failure is not.

2. Coupling certificate (review point "nothing tells a practitioner when an offline test can be trusted").
   For any coupling of an agent's own history with a logger history on the same task,
   |D_i| = |E[l_on - l_off]| <= E|l_on - l_off| =: delta_i, and for losses in [0, 1] the best coupling gives
   delta_i = TV between the laws of the decision (hence <= TV between history laws). Pairing by validation task gives
   an estimate of delta_i from data. Since L_i - L_j = (U_i - U_j) + (D_i - D_j),
     regret of the offline pick <= delta_{i*} + max_j delta_j, and
     the offline pick is online-best if U_j - U_{i*} > delta_{i*} + delta_j for every rival j.
   Reported per group: delta of the pick, max delta, |D| of the pick, the offline lead over the runner-up, the
   number of rivals the certificate does not rule out, whether the pick is certified, and the test regret of the
   offline pick (test loss minus the best test candidate's). DiscoveryWorld is skipped because its offline loss
   (answer error) is not its online loss (1 - progress), so D is not defined there.

    python analysis/analyze_stability.py

Writes tables/stability/{groups,summary}.csv and tables/stability_log.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_abstention as AB  # noqa: E402

OUT = AB.REPO / "tables" / "stability"
LOG = AB.REPO / "tables" / "stability_log.txt"
B, THRESHOLD, SEED, SPLITS = 2000, 0.10, 20261118, 200
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


def split_half(X: np.ndarray, strata, rng) -> float:
    n = len(X)
    groups = [np.arange(n)] if strata is None else [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    r = []
    for _ in range(SPLITS):
        a = np.zeros(n, bool)
        for g in groups:
            a[rng.permutation(g)[: len(g) // 2]] = True
        rho = spearmanr(X[a].mean(0), X[~a].mean(0)).correlation
        if np.isfinite(rho):
            r.append(rho)
    m = float(np.mean(r)) if r else np.nan
    return 2 * m / (1 + m) if np.isfinite(m) and m > -1 else np.nan


def assess(X, Lv, Lt, strata, rng, names, certify: bool) -> dict:
    K = X.shape[1]
    U, Lval, t = X.mean(0), Lv.mean(0), Lt.mean(0)
    i_off, i_on = int(np.argmin(U)), int(np.argmin(Lval))
    top3 = set(np.argsort(U, kind="stable")[:3].tolist())
    idx = AB.draws(len(X), strata, rng)
    off_b = X[idx].mean(1).argmin(1)
    on_b = Lv[idx].mean(1).argmin(1)
    exc_b = t[off_b] - t[on_b]
    share = np.bincount(off_b, minlength=K) / B
    out = {"K": K, "offline_pick": names[i_off], "online_pick": names[i_on],
           "rel_rank": split_half(X, strata, rng),
           "top1_off": float((off_b == i_off).mean()), "top1_on": float((on_b == i_on).mean()),
           "top3_off": float(np.isin(off_b, list(top3)).mean()),
           "fail_off": float((exc_b >= THRESHOLD).mean()), "excess_proc": float(exc_b.mean()),
           "pick_set": ";".join(f"{names[j]}={share[j]:.2f}" for j in np.argsort(-share) if share[j] >= 0.05),
           "regret_off": float(t[i_off] - t.min())}
    if certify:
        delta = np.abs(Lv - X).mean(0)
        D = Lval - U
        lead = U - U[i_off]
        rivals = [j for j in range(K) if j != i_off]
        open_ = [j for j in rivals if lead[j] <= delta[i_off] + delta[j]]
        out.update({"delta_pick": float(delta[i_off]), "absD_pick": float(abs(D[i_off])),
                    "delta_max": float(delta.max()), "delta_median": float(np.median(delta)),
                    "lead_runner_up": float(np.sort(lead)[1]) if K > 1 else np.nan,
                    "bound_regret": float(delta[i_off] + delta[rivals].max()),
                    "rivals_open": len(open_), "certified": len(open_) == 0})
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    settings = [("DPT", "darkroom", lambda: AB.dpt_groups("darkroom")), ("DPT", "bandit", lambda: AB.dpt_groups("bandit"))]
    settings += [("FT", e, lambda e=e: AB.text_groups(e, "ft")) for e in AB.TEXT_ENVS]
    settings += [("open", e, lambda e=e: AB.text_groups(e, "open")) for e in AB.TEXT_ENVS]
    settings += [("BoxingGym", "boxing", AB.boxing_groups), ("DW", "dw", AB.dw_groups)]
    out = []
    for pool, env, fn in settings:
        for g, X, Lv, Lt, strata, names in fn():
            r = assess(np.asarray(X, float), np.asarray(Lv, float), np.asarray(Lt, float), strata, rng, list(names),
                       certify=pool != "DW")
            out.append({"pool": pool, "env": env if pool not in ("BoxingGym", "DW") else g,
                        "group": g if pool not in ("BoxingGym", "DW") else "-", **r})
    d = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "groups.csv", index=False)
    agg = {"groups": ("K", "size"), "rel_rank": ("rel_rank", "mean"), "top1_off": ("top1_off", "mean"),
           "top1_off_min": ("top1_off", "min"), "top1_on": ("top1_on", "mean"), "top3_off": ("top3_off", "mean"),
           "fail_off": ("fail_off", "mean"), "excess_proc": ("excess_proc", "mean"), "regret_off": ("regret_off", "mean"),
           "delta_pick": ("delta_pick", "mean"), "absD_pick": ("absD_pick", "mean"), "delta_max": ("delta_max", "mean"),
           "lead_runner_up": ("lead_runner_up", "mean"), "bound_regret": ("bound_regret", "mean"),
           "rivals_open": ("rivals_open", "mean"), "certified": ("certified", "sum")}
    s = d.groupby(["pool", "env"], sort=False).agg(**agg).reset_index()
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    say("Pick stability and coupling certificate (metrics fixed in the docstring before any output was read)\n")
    say(s.round(3).to_string(index=False))
    say("\nPer group:")
    cols = ["pool", "env", "group", "K", "offline_pick", "rel_rank", "top1_off", "top1_on", "top3_off", "fail_off",
            "excess_proc", "regret_off", "delta_pick", "absD_pick", "delta_max", "lead_runner_up", "bound_regret",
            "rivals_open", "certified", "pick_set"]
    say(d[cols].round(3).to_string(index=False))
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
