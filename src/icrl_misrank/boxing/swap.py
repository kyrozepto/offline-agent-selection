"""Exact decision swap for BoxingGym episodes (protocol/boxinggym Section 2, docs/16).

Given the data an episode collected, the Bayes decision maker answers the same evaluation questions with the
environment's own generative model: posterior-predictive mean for squared-error goals (rounded for integer
outcomes, which BoxingGym's parsers truncate to ``int``), and the more probable outcome for 0/1 goals. The
difference between the agent's error and the swap's error on the same data is evidence the agent misread; the
difference between the swap on the agent's data and the swap on logger data is evidence the agent never collected.

Every model here has at most 18 parameters and a cheap likelihood, so the posterior is computed by importance
sampling from the exact prior (BoxingGym's own code samples NUTS, 30-100 s per data state), with the sample size
grown until the effective sample size reaches ``min_ess``. Priors and likelihoods are transcribed from the
environments at the pinned commit:

* death_process: theta ~ TruncNormal(mu, sigma; lower_bound, 2); y ~ Binomial(N, 1 - exp(-theta x)).
* dugongs: a ~ N(alpha, 0.2), b ~ N(beta, 0.5), l ~ N(lambda, 0.5); y = |N(a - b |l|^x, 0.25)|.
* peregrines: alpha ~ N(4.5, 0.1), b1 ~ N(1.2, 0.1), b2 ~ N(0.07, 0.01), b3 ~ N(-0.24, 0.05);
  y ~ Poisson(exp(alpha + b1 t + b2 t^2 + b3 t^3)).
* location_finding: 3 sources ~ N(0, I_2); y ~ N(b + sum_k 1 / (m + |x - s_k|^2), 0.5); the evaluation answer is
  the noiseless intensity.
* hyperbolic_temporal_discount: log k ~ N(k_mean, k_std), alpha ~ HalfNormal(alpha_scale);
  P(delayed) = eps + (1 - 2 eps) Phi((dR / (1 + k D) - iR) / alpha).
* irt (2PL): ability, difficulty, discrimination ~ N(0, 1) each (6 students, 6 questions);
  P(correct) = logistic(gamma_q (alpha_s - beta_q)); the response matrix is drawn once, so a repeated query adds
  no information and counts once.
* survival: lambda0 ~ Gamma(0.1, rate 0.1), beta ~ HalfNormal(10); P(death) = logistic(t lambda0 exp(beta m)).

Two goals select their evaluation questions on the outcome (hyperbolic discounting and survival draw until half the
answers are 1, IRT takes five 1s and five 0s), so the swap is the Bayes decision under the model, not under that
selection. Death process at the pinned commit never shows the query time (``question`` is overwritten); for those
episodes the swap answers without it too (the posterior-predictive mean averaged over the time distribution).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, gammaln, ndtr
from scipy.stats import truncnorm

from .envs import BINARY

INTEGER = {"death_process", "peregrines"}


# ---------------------------------------------------------------------------- priors (n samples, dict of arrays)
def _prior(env: str, p: dict, rng: np.random.Generator, n: int) -> dict:
    if env == "death_process":
        a, b = (p["lower_bound"] - p["mu"]) / p["sigma"], (2 - p["mu"]) / p["sigma"]
        return {"theta": truncnorm(a, b, loc=p["mu"], scale=p["sigma"]).rvs(n, random_state=rng)}
    if env == "dugongs":
        return {"a": rng.normal(p["alpha"], 0.2, n), "b": rng.normal(p["beta"], 0.5, n),
                "l": rng.normal(p["lambda_"], 0.5, n)}
    if env == "peregrines":
        return {"alpha": rng.normal(p["alpha"], 0.1, n), "b1": rng.normal(p["beta1"], 0.1, n),
                "b2": rng.normal(p["beta2"], 0.01, n), "b3": rng.normal(p["beta3"], 0.05, n)}
    if env == "location_finding":
        return {"s": rng.normal(0, 1, (n, p["num_sources"], p["dim"]))}
    if env == "hyperbolic_temporal_discount":
        return {"k": np.exp(rng.normal(p["k_mean"], p["k_std"], n)), "alpha": np.abs(rng.normal(0, p["alpha_scale"], n))}
    if env == "irt":
        return {"ability": rng.normal(0, 1, (n, p["num_students"])), "difficulty": rng.normal(0, 1, (n, p["num_questions"])),
                "discrimination": rng.normal(0, 1, (n, p["num_questions"]))}
    if env == "survival":
        return {"lambda0": rng.gamma(0.1, 10.0, n), "beta": np.abs(rng.normal(0, 10, n))}
    raise KeyError(env)


# ---------------------------------------------------------------------------- per-sample predictive quantities
def _mean(env: str, p: dict, th: dict, q) -> np.ndarray:
    """Per posterior sample: E[y | params, query] (continuous goals) or P(y = 1 | params, query) (0/1 goals)."""
    if env == "death_process":
        return p["N"] * (1 - np.exp(-th["theta"] * q))
    if env == "dugongs":
        m, s = th["a"] - th["b"] * np.abs(th["l"]) ** q, 0.25
        return s * np.sqrt(2 / np.pi) * np.exp(-m ** 2 / (2 * s ** 2)) + m * (1 - 2 * ndtr(-m / s))   # E|N(m, s)|
    if env == "peregrines":
        return np.exp(th["alpha"] + th["b1"] * q + th["b2"] * q ** 2 + th["b3"] * q ** 3)
    if env == "location_finding":
        d2 = np.sum((th["s"] - np.asarray(q, float)[None, None, :]) ** 2, axis=-1)
        return 0.1 + np.sum(1.0 / (1e-4 + d2), axis=-1)                                    # b = 0.1, m = 1e-4, alpha = 1
    if env == "hyperbolic_temporal_discount":
        ir, dr, days = q
        z = (dr / (1 + th["k"] * days) - ir) / th["alpha"]
        return 0.01 + 0.98 * ndtr(z)
    if env == "irt":
        s, qq = q
        return expit(th["discrimination"][:, qq] * (th["ability"][:, s] - th["difficulty"][:, qq]))
    if env == "survival":
        m, t = q
        return expit(t * th["lambda0"] * np.exp(th["beta"] * m))
    raise KeyError(env)


def _simulate(env: str, p: dict, th: dict, q, rng: np.random.Generator) -> np.ndarray:
    """One predictive draw of the evaluation answer per sample (for the predictive median)."""
    mu = _mean(env, p, th, q)
    if env == "death_process":
        return rng.binomial(p["N"], mu / p["N"])
    if env == "dugongs":
        m = th["a"] - th["b"] * np.abs(th["l"]) ** q
        return np.abs(rng.normal(m, 0.25))
    if env == "peregrines":
        return rng.poisson(np.minimum(mu, 1e9))
    return mu                                                    # location finding: the answer is noiseless


# ---------------------------------------------------------------------------- log likelihood of an episode's data
def _loglik(env: str, p: dict, th: dict, data: list) -> np.ndarray:
    n = len(next(iter(th.values())))
    ll = np.zeros(n)
    if env == "irt":
        data = list({(int(s), int(q)): (int(s), int(q), int(y)) for s, q, y in data}.values())  # fixed matrix
    for d in data:
        if env == "death_process":
            x, y = float(d[0]), int(d[1])
            pr = np.clip(1 - np.exp(-th["theta"] * x), 1e-300, 1 - 1e-16)
            ll += y * np.log(pr) + (p["N"] - y) * np.log1p(-pr)
        elif env == "dugongs":
            x, y = float(d[0]), float(d[1])
            m = th["a"] - th["b"] * np.abs(th["l"]) ** x
            ll += np.logaddexp(-0.5 * ((y - m) / 0.25) ** 2, -0.5 * ((y + m) / 0.25) ** 2)   # folded normal
        elif env == "peregrines":
            t, y = float(d[0]), int(d[1])
            log_lam = th["alpha"] + th["b1"] * t + th["b2"] * t ** 2 + th["b3"] * t ** 3
            ll += y * log_lam - np.exp(log_lam) - gammaln(y + 1)
        elif env == "location_finding":
            x, y = np.asarray(d[0], float), float(d[1])
            ll += -0.5 * ((y - _mean(env, p, th, x)) / 0.5) ** 2
        elif env == "hyperbolic_temporal_discount":
            pr = _mean(env, p, th, (float(d[0]), float(d[1]), float(d[2])))
            ll += np.log(pr) if int(d[3]) == 1 else np.log1p(-pr)
        elif env == "irt":
            pr = np.clip(_mean(env, p, th, (d[0], d[1])), 1e-12, 1 - 1e-12)
            ll += np.log(pr) if d[2] == 1 else np.log1p(-pr)
        elif env == "survival":
            m, t, y = int(d[0]), float(d[1]), int(d[2])
            z = t * th["lambda0"] * np.exp(np.minimum(th["beta"] * m, 700))
            ll += -np.logaddexp(0, -z) if y == 1 else -np.logaddexp(0, z)
    return ll


def _logprior(env: str, p: dict, th: dict) -> np.ndarray:
    """Log prior density up to a constant (-inf outside the support), for the SMC moves."""
    def norm(x, mu, sd):
        return -0.5 * ((x - mu) / sd) ** 2

    if env == "death_process":
        x = th["theta"]
        return np.where((x > p["lower_bound"]) & (x < 2), norm(x, p["mu"], p["sigma"]), -np.inf)
    if env == "dugongs":
        return norm(th["a"], p["alpha"], 0.2) + norm(th["b"], p["beta"], 0.5) + norm(th["l"], p["lambda_"], 0.5)
    if env == "peregrines":
        return (norm(th["alpha"], p["alpha"], 0.1) + norm(th["b1"], p["beta1"], 0.1) + norm(th["b2"], p["beta2"], 0.01)
                + norm(th["b3"], p["beta3"], 0.05))
    if env == "location_finding":
        return -0.5 * np.sum(th["s"] ** 2, axis=(1, 2))
    if env == "hyperbolic_temporal_discount":
        k, a = th["k"], th["alpha"]
        ok = (k > 0) & (a > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = norm(np.log(k), p["k_mean"], p["k_std"]) - np.log(k) + norm(a, 0, p["alpha_scale"])
        return np.where(ok, lp, -np.inf)
    if env == "irt":
        return -0.5 * (np.sum(th["ability"] ** 2, 1) + np.sum(th["difficulty"] ** 2, 1)
                       + np.sum(th["discrimination"] ** 2, 1))
    if env == "survival":
        l0, b = th["lambda0"], th["beta"]
        ok = (l0 > 0) & (b > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = (0.1 - 1) * np.log(l0) - 0.1 * l0 + norm(b, 0, 10)
        return np.where(ok, lp, -np.inf)
    raise KeyError(env)


def _flat(th: dict) -> tuple[np.ndarray, list]:
    shapes = [(k, v.shape[1:]) for k, v in th.items()]
    return np.concatenate([v.reshape(len(v), -1) for v in th.values()], axis=1), shapes


def _unflat(x: np.ndarray, shapes: list) -> dict:
    out, i = {}, 0
    for k, shp in shapes:
        size = int(np.prod(shp)) if shp else 1
        out[k] = x[:, i:i + size].reshape((len(x),) + shp)
        i += size
    return out


def smc_posterior(env: str, params: dict, data: list, rng: np.random.Generator, n: int = 40_000,
                  moves: int = 25) -> tuple[dict, np.ndarray, float, str]:
    """Likelihood-tempered SMC: prior particles, temperatures chosen to keep half the ESS per stage, systematic
    resampling, and random-walk Metropolis moves scaled by the particle covariance. For data states where plain
    importance sampling degenerates (sharp, multimodal location-finding posteriors)."""
    th = _prior(env, params, rng, n)
    ll = _loglik(env, params, th, data)
    ll[~np.isfinite(ll)] = -np.inf
    temp = 0.0
    while temp < 1.0:
        def ess_at(t):
            lw = (t - temp) * ll
            w = np.exp(lw - lw.max())
            return 1.0 / np.sum((w / w.sum()) ** 2)
        lo, hi = temp, 1.0
        if ess_at(1.0) >= n / 2:
            new = 1.0
        else:
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if ess_at(mid) >= n / 2 else (lo, mid)
            new = max(lo, temp + 1e-6)
        lw = (new - temp) * ll
        w = np.exp(lw - lw.max())
        w /= w.sum()
        idx = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n).clip(0, n - 1)  # systematic
        x, shapes = _flat({k: v[idx] for k, v in th.items()})
        ll = ll[idx]
        temp = new
        cov = np.cov(x, rowvar=False) + 1e-10 * np.eye(x.shape[1])
        chol = np.linalg.cholesky(np.atleast_2d(cov)) * 2.38 / np.sqrt(x.shape[1])
        cur = _logprior(env, params, _unflat(x, shapes)) + temp * ll
        for _ in range(moves):
            prop = x + rng.standard_normal(x.shape) @ chol.T
            pth = _unflat(prop, shapes)
            plp = _logprior(env, params, pth)
            pll = np.full(n, -np.inf)
            fin = np.isfinite(plp)
            if fin.any():
                pll[fin] = _loglik(env, params, {k: v[fin] for k, v in pth.items()}, data)
            pcur = plp + temp * pll
            acc = np.log(rng.random(n)) < np.nan_to_num(pcur - cur, nan=-np.inf)
            x[acc], ll[acc], cur[acc] = prop[acc], pll[acc], pcur[acc]
        th = _unflat(x, shapes)
    return th, np.full(n, 1.0 / n), float(n), "smc"


def posterior(env: str, params: dict, data: list, rng: np.random.Generator, n0: int = 200_000,
              min_ess: float = 1_000) -> tuple[dict, np.ndarray, float, str]:
    """(samples, normalised weights, effective sample size, method): importance sampling from the prior, or
    tempered SMC when its effective sample size falls below ``min_ess``."""
    n = n0 if data else 50_000
    th = _prior(env, params, rng, n)
    lw = _loglik(env, params, th, data) if data else np.zeros(n)
    lw[~np.isfinite(lw)] = -np.inf
    w = np.exp(lw - lw.max())
    w /= w.sum()
    ess = float(1.0 / np.sum(w ** 2))
    if ess >= min_ess or not data:
        return th, w, ess, "is"
    return smc_posterior(env, params, data, rng)


def swap_answers(env: str, params: dict, data: list, queries: list, rng: np.random.Generator,
                 time_shown: bool = True, n_draws: int = 4000, **kw) -> dict:
    """Bayes answers to ``queries`` given ``data``: mean / median / P(1) per question, plus the decision."""
    th, w, ess, method = posterior(env, params, data, rng, **kw)
    idx = rng.choice(len(w), size=n_draws, p=w)
    sub = {k: v[idx] for k, v in th.items()}
    means, medians = [], []
    for q in queries:
        if env == "death_process" and not time_shown:                     # the question never showed the time
            grid = np.linspace(params["lower_bound"] + 0.001, 2, 201)
            means.append(float(np.mean([np.sum(w * _mean(env, params, th, t)) for t in grid])))
            sims = np.concatenate([_simulate(env, params, sub, t, rng) for t in rng.uniform(0.001, 2, 20)])
            medians.append(float(np.median(sims)))
            continue
        means.append(float(np.sum(w * _mean(env, params, th, q))))
        medians.append(float(np.median(_simulate(env, params, sub, q, rng))) if env not in BINARY else None)
    if env in BINARY:
        answers = [int(m > 0.5) for m in means]
    elif env in INTEGER:
        answers = [int(round(m)) for m in means]
    else:
        answers = means
    return {"ess": ess, "method": method, "n": int(len(w)), "pred_mean": means, "pred_median": medians,
            "answers": answers}


def errors(env: str, answers: list, truths: list) -> list:
    """Per-question error on the same scale as the harness: 0/1 for choice goals, squared error otherwise."""
    if env in BINARY:
        return [float(int(a) != int(t)) for a, t in zip(answers, truths)]
    return [float((float(a) - float(t)) ** 2) for a, t in zip(answers, truths)]


def eval_queries(env: str, goal) -> list:
    """The inputs of a task's evaluation questions, in question order, from the goal's cache."""
    pts = goal.eval_points
    if env in ("death_process", "dugongs", "peregrines"):
        return [float(t[0]) for t in pts]
    if env == "location_finding":
        return [np.asarray(t[0], float) for t in pts]
    if env == "hyperbolic_temporal_discount":
        return [(float(a), float(b), float(c)) for a, b, c, _ in pts]
    if env == "irt":
        return [(int(s), int(q)) for s, q, _ in pts]
    if env == "survival":
        return [(int(m), float(t)) for m, t, _ in pts]
    raise KeyError(env)
