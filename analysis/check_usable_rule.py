"""Empirical check of the 'usable check' under Proposition 2 (exploratory, CPU, 2026-11-18 review). No model is run.

For every group whose offline and online losses are 0-1 losses of the same kind (DPT, fine-tuned and open-model text
pools; BoxingGym and DiscoveryWorld are excluded), the full validation set gives a reference deficit
D_i = mean(online - offline). We then draw B subsamples of n validation tasks, as a practitioner with n online runs per
candidate would, compute delta_hat_i = mean |l_own - l_logged| on the subsample and eps = sqrt(log(2K/alpha)/(2n)) (half of
alpha for the K deficit bounds, half for the K offline scores, whose two-sided margin eps_U = sqrt(log(4K/alpha)/(2m)) uses all m
validation tasks), and record
This is a resampling check within our validation sets (the reference D comes from the same tasks), not an independent
test; it shows the bound is not violated on our data and how wide leads must be. Revised after the independent review.
  coverage   share of draws in which |D_i| <= delta_hat_i + eps for all K candidates at once (claim: >= 1 - alpha)
  certified  share of draws in which the rule certifies the offline pick (lead > bounds sum + 2 eps + 2 eps_U)
  wrong      share of draws in which it certifies a pick that is not the best candidate on the test split
Settings fixed before running: alpha = 0.05, n in (25, 50, 100), B = 1000, seed 20261118.

    python analysis/check_usable_rule.py
Writes tables/stability/usable_rule.csv and appends to tables/stability_log.txt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_abstention as AB  # noqa: E402

ALPHA, B, SEED, NS = 0.05, 1000, 20261118, (25, 50, 100)
OUT = AB.REPO / "tables" / "stability"
LOG = AB.REPO / "tables" / "stability_log.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--csv-name", default="usable_rule.csv")
    ap.add_argument("--log-path", type=Path, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    settings = [("DPT", "darkroom", lambda: AB.dpt_groups("darkroom")), ("DPT", "bandit", lambda: AB.dpt_groups("bandit"))]
    settings += [("FT", e, lambda e=e: AB.text_groups(e, "ft")) for e in AB.TEXT_ENVS]
    settings += [("open", e, lambda e=e: AB.text_groups(e, "open")) for e in AB.TEXT_ENVS]
    rows = []
    for pool, env, fn in settings:
        for g, X, Lv, Lt, _, names in fn():
            X, Lv, Lt = (np.asarray(a, float) for a in (X, Lv, Lt))
            n_tasks, K = X.shape
            D = (Lv - X).mean(0)
            U = X.mean(0)
            i_off = int(np.argmin(U))
            best_test = int(np.argmin(Lt.mean(0)))
            for n in NS:
                eps = np.sqrt(np.log(2 * K / ALPHA) / (2 * n))
                eps_u = np.sqrt(np.log(4 * K / ALPHA) / (2 * n_tasks))   # two-sided offline-score bounds
                cov = cert = wrong = 0
                for _ in range(B):
                    idx = rng.choice(n_tasks, size=min(n, n_tasks), replace=False)
                    dh = np.abs(Lv[idx] - X[idx]).mean(0)
                    cov += bool(np.all(np.abs(D) <= dh + eps))
                    lead = U - U[i_off]
                    ok = all(lead[j] > dh[i_off] + dh[j] + 2 * eps + 2 * eps_u for j in range(K) if j != i_off)
                    cert += ok
                    wrong += ok and i_off != best_test
                rows.append({"pool": pool, "env": env, "group": g, "K": K, "n": n, "eps": eps,
                             "coverage": cov / B, "certified": cert / B, "wrong_certified": wrong / B})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / args.csv_name, index=False)
    s = d.groupby("n").agg(groups=("coverage", "size"), coverage_min=("coverage", "min"),
                           coverage_mean=("coverage", "mean"), certified_max=("certified", "max"),
                           wrong_certified_max=("wrong_certified", "max"), eps=("eps", "mean")).reset_index()
    text = "\nUsable-check validation (alpha = 0.05, B = 1000)\n" + s.round(4).to_string(index=False) + "\n"
    print(text)
    if args.log_path is not None:
        args.log_path.write_text(text.lstrip("\n"), encoding="utf-8")
    else:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
