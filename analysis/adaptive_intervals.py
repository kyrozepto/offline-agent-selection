"""Recompute the means and 95% intervals of the paper's adaptive selection table (Table 3) from the saved replays.

Each interval enumerates all 6^6 bootstrap samples of the six training seeds. A draw keeps the three environments
and all methods of a seed together. The 12 open-model and stage groups stay fixed.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "reference/instrument"
SEEDS = range(6)
# Regret as printed in the paper: fine-tuned faultloc, then the other 24 groups.
PAPER = {
    "successive halving": ("0.020 [0.007, 0.033]", "0.011 [0.010, 0.013]"),
    "LUCB": ("0.046 [0.027, 0.066]", "0.015 [0.013, 0.017]"),
    "uniform online": ("0.031 [0.016, 0.048]", "0.015 [0.012, 0.017]"),
    "A-OPS (offline prior)": ("0.125 [0.060, 0.194]", "0.014 [0.008, 0.023]"),
    "A-OPS (flat prior)": ("0.026 [0.011, 0.044]", "0.020 [0.016, 0.024]"),
    "S1 screen (top half) + halving": ("0.248 [0.180, 0.317]", "0.008 [0.007, 0.010]"),
}


def main():
    rows = pd.concat([pd.read_csv(TABLES / name) for name in ("a4_adaptive.csv", "a4b_aops.csv")])
    rows = rows[(rows.budget == 0.10) & rows.method.isin(PAPER)]
    data = rows.pivot(index="label", columns="method", values="regret")[list(PAPER)]
    fixed = data[~data.index.str.startswith("e2/")]
    if data.shape != (30, 6) or len(fixed) != 12 or data.isna().any().any():
        raise ValueError("Expected 18 fine-tuned and 12 fixed groups for six methods.")

    def by_seed(env):
        return data.loc[[f"e2/{env}/s{k}" for k in SEEDS]].to_numpy()

    groups = [by_seed("faultloc"),
              (by_seed("clinic") + by_seed("text_bandit") + fixed.sum().to_numpy() / 6) / 4]
    draws = np.array(list(itertools.product(SEEDS, repeat=6)))
    for column, (name, values) in enumerate(zip(("faultloc", "other 24 groups"), groups)):
        values = np.column_stack([values, values[:, 0] - values[:, 2]])
        low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)
        for method, mean, lo, hi in zip([*PAPER, "halving minus uniform"], values.mean(axis=0), low, high):
            cell = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
            print(f"{name:16} {method:31} {cell}")
            if method in PAPER and cell != PAPER[method][column]:
                raise ValueError(f"{name}, {method}: {cell} differs from the paper's {PAPER[method][column]}")
    print("All 12 entries match Table 3.")


if __name__ == "__main__":
    main()
