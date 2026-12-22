"""Statistics with the training seed as the unit of replication (outline, Section 11).

- Average paired task effects within each training seed; report all seed means.
- 95% t interval over the five seed means (transparent small-sample summary).
- Hierarchical paired bootstrap over seeds, then tasks within seeds
  (sensitivity analysis, following Agarwal et al. 2021).
- Holm correction across the two primary families when testing.
- Kaplan-Meier style recovery curves with right censoring at the budget.
- Discrimination and calibration metrics for the recovery diagnostic (H4).

Task count improves precision about environments; it never creates more
independent training runs. Wide intervals with five seeds are a real limitation.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as st


def seed_interval(seed_means, level: float = 0.95, popmean: float = 0.0) -> dict:
    x = np.asarray(seed_means, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    out = {"n_seeds": n, "mean": float(np.mean(x)) if n else np.nan}
    if n < 2:
        out.update({"sd": np.nan, "lo": np.nan, "hi": np.nan, "t": np.nan, "p": np.nan})
        return out
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(n)
    crit = float(st.t.ppf(0.5 + level / 2, df=n - 1))
    if se > 0:
        t = (out["mean"] - popmean) / se
        p = float(2 * st.t.sf(abs(t), df=n - 1))
    else:
        t, p = (np.inf if out["mean"] != popmean else 0.0), (0.0 if out["mean"] != popmean else 1.0)
    out.update({"sd": sd, "lo": out["mean"] - crit * se, "hi": out["mean"] + crit * se, "t": float(t), "p": p})
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    items = sorted(((p, k) for k, p in pvalues.items() if not np.isnan(p)))
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    for k, p in pvalues.items():
        adjusted.setdefault(k, np.nan)
    return adjusted


def hierarchical_bootstrap(df: pd.DataFrame, value: str, seed_col: str = "seed", n_boot: int = 10_000,
                           level: float = 0.95, rng_seed: int = 0) -> dict:
    """Resample seeds with replacement, then tasks within each sampled seed.

    The statistic is the mean of per-seed means (equal weight per training seed).
    """
    groups = [g[value].to_numpy(dtype=float) for _, g in df.groupby(seed_col)]
    groups = [g[~np.isnan(g)] for g in groups if np.isfinite(g).any()]
    S = len(groups)
    if S == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(rng_seed)
    point = float(np.mean([g.mean() for g in groups]))
    stats_ = np.empty(n_boot)
    chunk = 1000
    for lo in range(0, n_boot, chunk):
        hi = min(n_boot, lo + chunk)
        picks = rng.integers(0, S, size=(hi - lo, S))
        acc = np.zeros(hi - lo)
        for s in range(S):
            g = groups[s]
            draws = g[rng.integers(0, len(g), size=(hi - lo, len(g)))].mean(axis=1)
            acc += (picks == s).sum(axis=1) * draws
        stats_[lo:hi] = acc / S
    alpha = (1 - level) / 2
    return {"mean": point, "lo": float(np.quantile(stats_, alpha)), "hi": float(np.quantile(stats_, 1 - alpha))}


def paired_seed_effects(a: pd.DataFrame, b: pd.DataFrame, metric: str, keys=("seed", "task_id")) -> pd.DataFrame:
    """Per-task paired differences a - b joined on ``keys``; returns task-level rows."""
    m = a[list(keys) + [metric]].merge(b[list(keys) + [metric]], on=list(keys), suffixes=("_a", "_b"))
    m["diff"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    return m


def survival_curve(times: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Fraction not yet recovered after t interactions (nan = censored at the horizon).

    All tasks share the same administrative censoring time, so Kaplan-Meier
    reduces to the empirical survival function on [0, horizon].
    """
    t = np.arange(horizon + 1)
    x = np.asarray(times, dtype=float)
    x = np.where(np.isnan(x), np.inf, x)
    surv = (x[None, :] > t[:, None]).mean(axis=1)
    return t, surv


def auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = st.rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Logistic:
    """Tiny L2-regularised logistic regression (no sklearn dependency)."""

    def __init__(self, l2: float = 1e-3) -> None:
        self.l2 = l2
        self.w: np.ndarray | None = None
        self.mu = None
        self.sd = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return np.column_stack([np.ones(len(Z)), Z])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        X = np.atleast_2d(np.asarray(X, dtype=float).T).T if np.ndim(X) == 1 else np.asarray(X, dtype=float)
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-12
        D = self._design(X)
        y = np.asarray(y, dtype=float)

        def f(w):
            z = D @ w
            ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * self.l2 * np.sum(w[1:] ** 2)
            g = D.T @ (1 / (1 + np.exp(-z)) - y)
            g[1:] += self.l2 * w[1:]
            return ll, g

        res = optimize.minimize(f, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B")
        self.w = res.x
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float).T).T if np.ndim(X) == 1 else np.asarray(X, dtype=float)
        return 1 / (1 + np.exp(-(self._design(X) @ self.w)))
