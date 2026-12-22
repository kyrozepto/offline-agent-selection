"""Recalculate the first and only look at 300 fresh peregrines tasks."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ENV = "peregrines"
OFFLINE_PICK, ONLINE_PICK = "qwen3-32b-fp8", "phi4"        # zoo eligibility.json, frozen 2026-10-23 (38d3dab)
SPLIT = "replication"
LOOKS = (300, 600, 1000)                                   # complete paired tasks at each look
N_MAX = LOOKS[-1]
DELTA0 = 0.10                                              # practical threshold, H0: delta <= DELTA0
ALPHA = 0.05                                               # one-sided
EPS = 15.234                                               # zoo Section 4 (scripts/boxing_metric_constants.py)
N_EVALS = 10


# --------------------------------------------------------------------------- design

def spent(t: float, alpha: float = ALPHA) -> float:
    """Lan-DeMets O'Brien-Fleming-type alpha spending, one-sided: 2 - 2 Phi(z_{1 - alpha/2} / sqrt(t))."""
    return 0.0 if t <= 0 else float(2.0 - 2.0 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / math.sqrt(t)))


def paired_differences(root: Path, n: int) -> tuple[np.ndarray, dict]:
    """d_i for task indices 0..n-1 of the replication split: log(E_off + eps) - log(E_on + eps), where E is the mean
    error over the ten questions with unparsed answers (and context-overflow episodes, zoo D2) replaced by the
    zero-data swap's error. Tasks without both online episodes or the zero swap are excluded and counted."""
    from icrl_misrank.boxing.analysis import load, task_table
    eps, swap = load(root, (SPLIT,))
    tt = task_table(eps, swap)
    tt = tt[(tt.env == ENV) & tt.seed.between(SPLIT_SEED0, SPLIT_SEED0 + n - 1)]
    wide = tt.pivot_table(index="seed", columns="candidate", values="E_online")
    need = [OFFLINE_PICK, ONLINE_PICK]
    have = wide.reindex(columns=need).dropna()
    d = np.log(have[OFFLINE_PICK].to_numpy() + EPS) - np.log(have[ONLINE_PICK].to_numpy() + EPS)
    missing = sorted(set(range(SPLIT_SEED0, SPLIT_SEED0 + n)) - set(int(s) for s in have.index))
    info = {"tasks_planned": n, "tasks_complete": int(len(have)), "tasks_excluded": int(n - len(have)),
            "seeds_excluded": missing,
            "complete_prefix": (missing[0] - SPLIT_SEED0) if missing else n}
    return d, info


SPLIT_SEED0 = 5_000                                        # envs.SPLIT_BASE["replication"] (checked in tests)



if __name__ == "__main__":
    d, info = paired_differences(Path("runs/boxing/replication"), LOOKS[0])
    if info["tasks_complete"] != LOOKS[0]:
        raise SystemExit("Incomplete replication")
    boundary = stats.norm.isf(spent(len(d) / N_MAX))
    se = d.std(ddof=1) / math.sqrt(len(d))
    z = (d.mean() - DELTA0) / se
    row = dict(n=len(d), mean=d.mean(), se=se, z=z, boundary=boundary,
               repeated_lower_bound=d.mean() - boundary * se)
    print(row, "error ratio", math.exp(d.mean()))
    pd.DataFrame([row]).to_csv("tables/replication.csv", index=False)
