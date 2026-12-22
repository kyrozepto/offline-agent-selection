"""Analyses for the 2026-11-17 review (exploratory, post hoc, CPU only, no model is run).

  prior   R2: the logger-referenced split of Proposition 2 (D = D_info + D_read, analyze_decomposition.py) with the exact Bayes
          reader at the training prior q_train = 0.05 instead of the split prior. Picks do not change (they depend on
          U and L only), so only the split between information and reading penalties moves.
  boxing  R3: procedure-level excess for BoxingGym (validation tasks redrawn and both selectors pick again, test
          tasks redrawn), the estimand of Section 4. Replays the random stream of boxing.analysis.test_stage so the
          saved interval (results.json, boot95_with_selection) is reproduced exactly, then adds the mean and the share
          of positive draws, which were not saved.

    python analysis/analyze_prior_and_boxing.py

Writes tables/prior_and_boxing/*.csv and tables/prior_and_boxing_log.txt.
Does not touch tables/t1* (t1/ is an input hashed into protocol/logger_prediction).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
import analyze_decomposition as T1  # noqa: E402
from icrl_misrank.boxing import analysis as BA  # noqa: E402

OUT = REPO / "tables" / "prior_and_boxing"
LOG = REPO / "tables" / "prior_and_boxing_log.txt"
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


# --------------------------------------------------------------------------- R2

def terms(valid: pd.DataFrame, bq: pd.DataFrame, lengths: list[int], prior: str) -> pd.DataFrame:
    """Per-task L, U, D, D_info, D_read for the uniform logger, curve variant, at the split or training prior."""
    U = np.mean([valid[f"offline_loss_L{L}"].to_numpy() for L in lengths], axis=0)
    key = "bq" if prior == "split" else "bt"
    Bl = np.mean([bq[f"uniform_{key}_L{L}"].to_numpy() for L in lengths], axis=0)
    Lmm = valid.online_terminal_loss.to_numpy()
    Lmo = (valid.online_bayes_loss if prior == "split" else valid.online_bayes_loss_qtrain).to_numpy()
    D = Lmm - U
    return pd.DataFrame({"L": Lmm, "U": U, "D": D, "D_info": Lmo - Bl, "D_read": (Lmm - Lmo) - (U - Bl)})


def prior_study() -> pd.DataFrame:
    rows = []
    for env in T1.ENVS:
        bq, lengths = T1.logger_bayes(env)
        cands = []
        for group, cand, d in T1.candidates(env):
            if not group.startswith("ft"):
                continue
            valid = pd.read_csv(d / "valid.csv.gz")
            assert len(valid) == len(bq)
            for L in lengths:   # regenerated logger histories must reproduce the saved training-prior Bayes losses
                assert np.abs(valid[f"offline_bayes_L{L}"].to_numpy() - bq[f"uniform_bt_L{L}"].to_numpy()).max() == 0
            for prior in ("split", "train"):
                t = terms(valid, bq, lengths, prior)
                assert np.abs(t.D - t.D_info - t.D_read).max() < 1e-12
                cands.append({"env": env, "group": group, "candidate": cand, "prior": prior, **t.mean().to_dict()})
        c = pd.DataFrame(cands)
        for (group, prior), g in c.groupby(["group", "prior"]):
            g = g.reset_index(drop=True)
            a, b = g.loc[int(g.U.idxmin())], g.loc[int(g.L.idxmin())]
            rows.append({"env": env, "group": group, "prior": prior, "offline_pick": a.candidate,
                         "online_pick": b.candidate, "gap_L": a.L - b.L, "use_adv": a.U - b.U,
                         "info_pen": a.D_info - b.D_info, "read_pen": a.D_read - b.D_read})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- R3 BoxingGym

def boxing_procedure() -> pd.DataFrame:
    """Replays test_stage's random stream (default_rng(0); per environment with >= 2 candidates: 10,000 test
    bootstrap draws, 2,000 procedure-level draws, 2,000 tau draws) on the saved task tables."""
    root = REPO / "runs" / "boxing" / "zoo"
    res = json.loads((root / "analysis" / "results.json").read_text())
    elig = json.loads((root / "eligibility.json").read_text())
    tv = pd.read_csv(root / "analysis" / "tasks_valid.csv")
    tt = pd.read_csv(root / "analysis" / "tasks_test.csv")
    rng = np.random.default_rng(0)
    rows = []
    for env in BA.ENVS:
        info = elig["envs"][env]
        cands = info["candidates"]
        if len(cands) < 2:
            continue
        on_t = BA.matrix(tt, env, cands, "e_online")
        on_v, off_v = BA.matrix(tv, env, cands, "e_online"), BA.matrix(tv, env, cands, "e_offline")
        i1, i2 = cands.index(info["pick_S1_offline"]), cands.index(info["pick_online"])
        diff = on_t[:, i1] - on_t[:, i2]
        for _ in range(10_000):
            rng.integers(0, len(diff), len(diff))
        sel, sel_full, picks = [], [], []
        for _ in range(2_000):
            bv = rng.integers(0, len(on_v), len(on_v))
            bt = rng.integers(0, len(on_t), len(on_t))
            j1 = cands.index(BA.pick(dict(zip(cands, off_v[bv].mean(0)))))
            j2 = cands.index(BA.pick(dict(zip(cands, on_v[bv].mean(0)))))
            sel.append(on_t[bt, j1].mean() - on_t[bt, j2].mean())
            sel_full.append(on_t[:, j1].mean() - on_t[:, j2].mean())
            picks.append((cands[j1], cands[j2]))
        for _ in range(2_000):
            rng.integers(0, len(on_t), len(on_t))
        sel, sel_full = np.array(sel), np.array(sel_full)
        saved = res["envs"][env]["Z1"]["boot95_with_selection"]
        lo, hi = float(np.quantile(sel, 0.025)), float(np.quantile(sel, 0.975))
        assert np.allclose([lo, hi], saved), (env, lo, hi, saved)
        p = pd.Series(picks)
        rows.append({"env": env, "eligible": info["eligible"], "n_valid": len(on_v), "n_test": len(on_t),
                     "frozen_excess": float(diff.mean()),
                     "proc_mean": float(sel.mean()), "proc_lo": lo, "proc_hi": hi,
                     "proc_median": float(np.median(sel)), "share_pos": float((sel > 0).mean()),
                     "share_above_010": float((sel > 0.10).mean()),
                     "valid_only_mean": float(sel_full.mean()), "share_pos_valid_only": float((sel_full > 0).mean()),
                     "share_frozen_offline_pick": float((p.str[0] == info["pick_S1_offline"]).mean()),
                     "share_frozen_online_pick": float((p.str[1] == info["pick_online"]).mean()),
                     "top_offline_picks": p.str[0].value_counts(normalize=True).head(3).round(3).to_dict()})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    say("2026-11-17 review analyses (exploratory, post hoc, CPU only)")

    pr = prior_study()
    pr.to_csv(OUT / "prior_split.csv", index=False)
    say("\nR2. Logger-referenced split (uniform logger, curve, validation q = 0.5), fine-tuned pool, by reference prior")
    say("gap = use_adv + info_pen + read_pen (offline pick minus online pick)")
    for env, ge in pr.groupby("env"):
        for prior in ("split", "train"):
            g = ge[ge.prior == prior]
            fail = g[g.offline_pick != g.online_pick]
            say(f"  {env:11s} {prior:5s} mean gap {g.gap_L.mean():+.3f} use {g.use_adv.mean():+.3f} "
                f"info {g.info_pen.mean():+.3f} read {g.read_pen.mean():+.3f} | read > info in "
                f"{(fail.read_pen > fail.info_pen).sum()} of {len(fail)} groups with different picks "
                f"(of {len(g)}); read > 0 in {(fail.read_pen > 0).sum()}")
    say("faultloc per seed (read_pen / info_pen):")
    f = pr[pr.env == "faultloc"].pivot(index="group", columns="prior", values=["read_pen", "info_pen"])
    for grp, r in f.iterrows():
        say(f"  {grp}: split {r[('read_pen', 'split')]:+.3f} / {r[('info_pen', 'split')]:+.3f}   "
            f"train {r[('read_pen', 'train')]:+.3f} / {r[('info_pen', 'train')]:+.3f}")

    bx = boxing_procedure()
    bx.to_csv(OUT / "boxing_procedure.csv", index=False)
    say("\nR3. BoxingGym procedure-level excess (log-error ratio; saved interval reproduced exactly)")
    for _, r in bx.iterrows():
        say(f"  {r.env:28s} elig={str(r.eligible):5s} nv={r.n_valid} nt={r.n_test} frozen {r.frozen_excess:+.3f} | "
            f"procedure mean {r.proc_mean:+.3f} median {r.proc_median:+.3f} [{r.proc_lo:+.3f}, {r.proc_hi:+.3f}] "
            f"pos {r.share_pos:.2f} >0.10 {r.share_above_010:.2f} | valid-only mean {r.valid_only_mean:+.3f} "
            f"pos {r.share_pos_valid_only:.2f} | frozen picks kept off {r.share_frozen_offline_pick:.2f} "
            f"on {r.share_frozen_online_pick:.2f} | offline picks {r.top_offline_picks}")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
