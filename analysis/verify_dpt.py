"""Independent re-derivation of the DPT study’s H1 selection effect from per-task outputs.

Written from scratch for the paper (does not import icrl_misrank): plain-argmin picks on the
validation split, effect = mean test terminal loss of the offline pick minus the online pick.
Usage: python verify_dpt.py <dir with <family>__<method>__s<seed>/{selection_tasks,A}.csv.gz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root = Path(sys.argv[1])
OFFLINE = {"darkroom": ["offline_loss_E1", "offline_loss_E3", "offline_loss_E10"],
           "bandit": ["offline_loss_L16", "offline_loss_L64", "offline_loss_L128"]}

for fam in ["darkroom", "bandit"]:
    out = {s: [] for s in ["test_q05", "test_q50", "test_q95"]}
    rare_visit = []
    for seed in range(5):
        val, test = [], []
        for d in root.glob(f"{fam}__*__s{seed}"):
            method = d.name.split("__")[1]
            st = pd.read_csv(d / "selection_tasks.csv.gz")
            st = st[st.split == "valid"]
            cols = [c for c in OFFLINE[fam] if c in st.columns]
            g = st.groupby("checkpoint")
            for ck, gg in g:
                val.append(dict(cand=f"{method}@{ck}", off=gg[cols].mean(axis=1).mean(),
                                on=gg.online_terminal_loss.mean()))
            a = pd.read_csv(d / "A.csv.gz")
            a["cand"] = method + "@" + a.checkpoint.astype(str)
            test.append(a)
        val = pd.DataFrame(val)
        test = pd.concat(test)
        i_off = val.loc[val.off.idxmin(), "cand"]
        i_on = val.loc[val.on.idxmin(), "cand"]
        for s in out:
            t = test[test.split == s].groupby("cand").terminal_loss.mean()
            out[s].append(t[i_off] - t[i_on])
        print(f"{fam} seed {seed}: offline pick {i_off}  online pick {i_on}")
        if fam == "darkroom":
            r = test[(test.split == "test_q50") & (test.regime == 1)]
            rare_visit.append(r.groupby("cand").visited_rare_side.mean()[[i_off, i_on]].values)
    for s, v in out.items():
        v = np.array(v); m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
        if s == "test_q50" and "--fresh" not in sys.argv[2:]:
            expected = {"darkroom": 0.5080, "bandit": 0.0086}[fam]
            np.testing.assert_allclose(m, expected, rtol=0, atol=0.00005, err_msg=fam)
        h = stats.t.ppf(0.975, len(v) - 1) * se
        print(f"  {fam} {s}: effect {m:.4f}  95% t CI [{m-h:.4f}, {m+h:.4f}]  seeds {np.round(v,4)}")
    if rare_visit:
        rv = np.array(rare_visit)
        print(f"  darkroom q50 rare tasks, share visiting rare side: offline pick {rv[:,0].mean():.3f}, online pick {rv[:,1].mean():.3f}")
