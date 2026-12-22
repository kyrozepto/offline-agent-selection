"""Active offline policy selection (A-OPS) replayed next to successive halving and LUCB (exploratory, post hoc).

A-OPS (Konyushkova et al., 2021) puts a Gaussian process over the candidates, uses an offline estimate of each
candidate's value as the GP prior mean, uses a kernel built from how differently two candidates act on the logged
data, and spends the online budget one episode at a time on the candidate with the best optimistic bound. Here it
reads the same per-task files as `analyze_instrument.py` (A4) and is replayed on the same 100 random task orders per
group, so its regret is directly comparable with the uniform, halving and LUCB rows of `a4_adaptive.csv`.

Adaptation to this study (no model is run):
  * value       online terminal loss per validation task (lower is better), as in A4
  * prior mean  the candidate's offline score S1 (`offline_curve`), the score the paper shows can be inverted;
                a "flat prior" variant uses the pooled mean instead, isolating what the offline prior adds
  * kernel      Matern-5/2 on the behavioural distance between two candidates on the logged histories, the mean
                root-mean-square difference of their per-task offline losses (the analogue of A-OPS's action distance
                on logged states); amplitude, length scale and noise are refitted by marginal likelihood
  * acquisition GP lower confidence bound with the GP-UCB schedule, one task per step, each candidate drawing
                tasks in its own random order without replacement; the pick is the lowest posterior mean
  * cost        online share of the K x 150 evaluations, plus the offline test's cost (A-OPS needs the offline
                score for every candidate, like the screening rows of A4)

    python analysis/analyze_aops.py [--reps 100]

Writes tables/instrument/a4b_aops.csv and prints the regret table next to the A4 methods.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_instrument as I  # noqa: E402
from finetuned_pool import analysis_tables, expand, group_rng  # noqa: E402

FRACS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
REFIT_EVERY = 25


def matern52(D: np.ndarray, ell: float) -> np.ndarray:
    r = math.sqrt(5.0) * D / ell
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


class GPSelector:
    """GP over K arms with per-arm sufficient statistics (sum, count) of i.i.d. task losses."""

    def __init__(self, D: np.ndarray, prior_mean: np.ndarray, noise_var: float):
        self.D, self.m0 = D, prior_mean
        self.K = len(prior_mean)
        pos = D[np.triu_indices(self.K, 1)]
        self.d_med = float(np.median(pos[pos > 0])) if (pos > 0).any() else 1.0
        self.ell, self.amp, self.noise = self.d_med, max(float(np.var(prior_mean)), 1e-3), noise_var

    def posterior(self, s: np.ndarray, n: np.ndarray):
        Kf = self.amp * matern52(self.D, self.ell)
        obs = n > 0
        if not obs.any():
            return self.m0.copy(), np.sqrt(np.diag(Kf))
        ybar = s[obs] / n[obs]
        Koo = Kf[np.ix_(obs, obs)] + np.diag(self.noise / n[obs])
        Kao = Kf[:, obs]
        c = np.linalg.cholesky(Koo + 1e-8 * self.amp * np.eye(obs.sum()))
        alpha = np.linalg.solve(c.T, np.linalg.solve(c, ybar - self.m0[obs]))
        mu = self.m0 + Kao @ alpha
        v = np.linalg.solve(c, Kao.T)
        var = np.clip(np.diag(Kf) - (v * v).sum(0), 1e-12, None)
        return mu, np.sqrt(var)

    def refit(self, s: np.ndarray, n: np.ndarray, sq: np.ndarray):
        """Noise from pooled within-arm variance; amplitude and length scale by grid marginal likelihood."""
        obs = n > 1
        if obs.sum() >= 1:
            within = (sq[obs] - s[obs] ** 2 / n[obs]).sum() / max(1, (n[obs] - 1).sum())
            self.noise = max(float(within), 1e-4)
        obs = n > 0
        if obs.sum() < 2:
            return
        ybar = s[obs] / n[obs] - self.m0[obs]
        best = (-np.inf, self.ell, self.amp)
        for ell in self.d_med * np.array([0.25, 0.5, 1.0, 2.0, 4.0]):
            for amp in (0.003, 0.01, 0.03, 0.1, 0.3):
                Koo = amp * matern52(self.D[np.ix_(obs, obs)], ell) + np.diag(self.noise / n[obs])
                sign, logdet = np.linalg.slogdet(Koo)
                if sign <= 0:
                    continue
                ll = -0.5 * (ybar @ np.linalg.solve(Koo, ybar) + logdet)
                if ll > best[0]:
                    best = (ll, ell, amp)
        _, self.ell, self.amp = best


def run_aops(L: np.ndarray, D: np.ndarray, prior: np.ndarray, budgets: list[int], rng, delta: float = 0.1) -> list[int]:
    """One anytime A-OPS run up to max(budgets); returns the pick (lowest posterior mean) at each budget."""
    T, K = L.shape
    orders = [rng.permutation(T) for _ in range(K)]
    s, sq, n = np.zeros(K), np.zeros(K), np.zeros(K, int)
    pooled = float(np.var(L)) if np.var(L) > 0 else 0.05
    gp = GPSelector(D, prior, noise_var=pooled)
    picks, targets, spent = [], sorted(budgets), 0
    ti = 0
    while ti < len(targets):
        while ti < len(targets) and spent >= targets[ti]:
            mu, _ = gp.posterior(s, n)
            picks.append(int(np.argmin(mu)))
            ti += 1
        if ti >= len(targets):
            break
        mu, sd = gp.posterior(s, n)
        beta = 2.0 * math.log(K * (spent + 1) ** 2 * math.pi ** 2 / (6.0 * delta))
        lcb = mu - math.sqrt(beta) * sd
        lcb[n >= T] = np.inf
        k = int(np.argmin(lcb))
        if not np.isfinite(lcb[k]):          # every arm exhausted
            spent = targets[-1]
            continue
        x = L[orders[k][n[k]], k]
        s[k] += x
        sq[k] += x * x
        n[k] += 1
        spent += 1
        if spent % REFIT_EVERY == 0:
            gp.refit(s, n, sq)
    return picks


def aops(groups: list[dict], s1_cost: float, rng, reps: int) -> pd.DataFrame:
    rows = []
    for gr in groups:
        g_rng = group_rng(rng, gr, "aops")
        K = len(gr["cands"])
        L = I.score_matrix(gr, "online_terminal_loss", 1.0, None)
        test = gr["test"][I.PRIMARY][0].mean(0)
        best = test.min()
        Xoff = I.score_matrix(gr, "offline_curve", 1.0, None)
        off = np.nanmean(Xoff, axis=0)
        D = np.sqrt(np.nanmean((Xoff[:, :, None] - Xoff[:, None, :]) ** 2, axis=0))   # RMS: Euclidean, so the kernel is PD
        budgets = [max(K, int(round(f * K * L.shape[0]))) for f in FRACS]
        variants = {"A-OPS (offline prior)": off, "A-OPS (flat prior)": np.full(K, float(off.mean()))}
        for name, prior in variants.items():
            picks = np.array([run_aops(L, D, prior, budgets, g_rng) for _ in range(reps)])   # reps x budgets
            for j, (f, B) in enumerate(zip(FRACS, budgets)):
                rows.append({"label": gr["label"], "pool": gr["pool"], "env": gr["env"], "method": name,
                             "budget": f, "frac_online": B / (K * L.shape[0]),
                             "cost": B / (K * L.shape[0]) + (s1_cost if "offline" in name else 0.0),
                             "regret": float(np.mean(test[picks[:, j]]) - best)})
        print(f"  {gr['label']:30s} K={K:2d}  offline-prior regret at 10%: "
              f"{[r['regret'] for r in rows if r['label'] == gr['label'] and r['budget'] == 0.1][0]:.3f}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=I.REPO / "runs")
    ap.add_argument("--out", type=Path, default=I.REPO / "tables/instrument")
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    tables = analysis_tables(a.runs, "zoo", "e2_eval", "heldout")
    protocol = I.A.load_protocol()
    rng = np.random.default_rng(I.RNG_SEED + 7)
    data = I.A.collect(a.runs, expand("e2_eval", "zoo", "heldout"), "final")
    groups = I.build_groups(data, protocol)
    cost = pd.read_csv(tables / "cost_by_part.csv")
    cost = cost[cost.pool.isin(["e2", "zoo"])].groupby("part").seconds.sum()
    s1_cost = float(cost["S1"] / cost["oracle"])
    print(f"{len(groups)} groups, S1 cost {s1_cost:.2f}")

    ad = aops(groups, s1_cost, rng, a.reps)
    ad.to_csv(a.out / "a4b_aops.csv", index=False)

    a4 = pd.read_csv(I.REPO / "tables/instrument/a4_adaptive.csv")
    a4 = a4[a4.label.isin(ad.label.unique())]
    both = pd.concat([a4, ad], ignore_index=True)
    is_fl = both.label.str.startswith("e2/faultloc")
    both["fam"] = np.where(is_fl, "e2 faultloc", f"other {both.loc[~is_fl, 'label'].nunique()} groups")
    pd.set_option("display.width", 220)
    print("\nmean test regret by budget (share of K x 150 online evaluations)")
    print(both.groupby(["fam", "method", "budget"]).regret.mean().unstack("budget").round(3).to_string())


if __name__ == "__main__":
    main()
