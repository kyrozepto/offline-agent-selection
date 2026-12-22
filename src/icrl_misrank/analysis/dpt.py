"""Aggregate the DPT selection and intervention tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate as AG
from . import stats as S


def _primary_split(protocol: dict, phase: str) -> str:
    split = protocol["primary"]["primary_split"]
    return split.replace("test_", "pilot_") if phase == "pilot" else split


def _bootstrap_column(summary: pd.DataFrame, task_rows: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    if summary.empty or task_rows.empty:
        return summary
    lo, hi = [], []
    for _, r in summary.iterrows():
        g = task_rows[(task_rows.family == r.family) & (task_rows.method == r.method) & (task_rows.split == r.split)]
        b = S.hierarchical_bootstrap(g, "diff", n_boot=n_boot) if not g.empty else {"lo": np.nan, "hi": np.nan}
        lo.append(b["lo"])
        hi.append(b["hi"])
    return summary.assign(boot_lo=lo, boot_hi=hi)


def _suffix(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    return df.assign(method=df.method + suffix) if suffix and not df.empty else df


def _holm(summary: pd.DataFrame, families: list[str], split: str, column: str = "holm_p") -> pd.DataFrame:
    if summary.empty:
        return summary
    summary = summary.copy()
    keys = {f"{r.family}/{r.method}": r.p for _, r in summary[summary.split == split].iterrows()
            if f"{r.family}/{r.method}" in families}
    adj = S.holm(keys)
    summary[column] = [adj.get(f"{r.family}/{r.method}", np.nan) if r.split == split else np.nan
                       for _, r in summary.iterrows()]
    return summary


def run_analysis(run_root: Path, experiment: str = "core", phase: str = "final") -> None:
    out = run_root / "dpt_summary"
    out.mkdir(parents=True, exist_ok=True)
    protocol = AG.load_protocol()
    stats_cfg = protocol["statistics"]
    data = AG.collect(run_root, experiment, phase)
    primary = _primary_split(protocol, phase)
    A, C, sel = data["A"], data["C"], data["selection"]
    present = set(A.family) if not A.empty else set()
    families = [f for f in protocol["primary"]["families"] if f in present] or sorted(present)
    n_boot = int(stats_cfg.get("bootstrap_replicates", 10000))
    tables: dict[str, pd.DataFrame] = {}

    # H1 - the primary test runs on the candidate pools (pretraining recipes x checkpoints, matched
    # adaptation-curve selectors; protocol.yaml h1_pools). The estimand (h1_estimand) is each selector's
    # expected pick over resamples of the validation tasks; the plain argmin is the sensitivity row
    # "<pool>[argmin]". The within-run test as first preregistered (each run's own checkpoints,
    # full-length scores) is reported next to it.
    metric = protocol["primary"]["h1_metric"]
    pools = protocol["primary"].get("h1_pools") or {}
    sel_keys = protocol["primary"].get("h1_selectors") or {"offline": "offline_curve", "online": "online_curve"}
    psel = AG.pool_selection(sel, pools, sel_keys["offline"], sel_keys["online"]) \
        if (not sel.empty and pools) else pd.DataFrame()
    boot = protocol["primary"].get("h1_selection_bootstrap") or {}
    weights = AG.pool_pick_weights(data["selection_tasks"], pools, sel_keys["offline"], sel_keys["online"],
                                   n_boot=int(boot.get("replicates", 2000)), rng_seed=int(boot.get("rng_seed", 0)),
                                   stratify=boot.get("stratify", "regime")) if pools else pd.DataFrame()
    expected_primary = protocol["primary"].get("h1_estimand", "argmin") == "expected_pick"
    argmin_sfx, expected_sfx = ("[argmin]", "") if expected_primary else ("", "[expected_pick]")

    def h1_all(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        parts = [_suffix(AG.h1_pool_expected_effects(frame, weights, col), expected_sfx),
                 _suffix(AG.h1_pool_effects(frame, psel, col), argmin_sfx) if not psel.empty else pd.DataFrame(),
                 AG.h1_effects(frame, sel, col) if not sel.empty else pd.DataFrame()]
        return pd.concat([p for p in parts if not p.empty], ignore_index=True) if any(not p.empty for p in parts) \
            else pd.DataFrame()

    h1 = h1_all(A, metric)
    if not h1.empty:
        s = AG.summarise_effects(h1, ["family", "method", "split"], protocol=protocol)
        task_rows = pd.concat([_suffix(AG.h1_pool_expected_task_rows(A, weights, metric), expected_sfx),
                               _suffix(AG.h1_pool_task_rows(A, psel, metric), argmin_sfx) if not psel.empty
                               else pd.DataFrame(),
                               AG.h1_task_rows(A, sel, metric)], ignore_index=True)
        s = _bootstrap_column(s, task_rows, n_boot)
        tables["H1 selection effect (terminal loss)"] = _holm(s, stats_cfg["holm_families"]["H1"], primary)
        h1r = [h1_all(A[A[col].notna()], col) for col in protocol["primary"]["h1_secondary"]
               if col in A.columns and A[col].notna().any()]
        h1r = [x for x in h1r if not x.empty]
        if h1r:
            tables["H1 selection effect (cumulative online outcome)"] = AG.summarise_effects(
                pd.concat(h1r), ["family", "method", "split", "metric"], protocol=protocol)
        tables["H1 per-seed choices"] = h1[["family", "method", "seed", "split", "offline_ckpt", "online_ckpt",
                                            "oracle_ckpt", "effect", "effect_rare", "offline_excess_vs_oracle"]]
    if not psel.empty:
        tables["H1 pool picks (validation)"] = psel.drop(columns=["members"])
        if not weights.empty:
            tables["H1 pool pick frequencies (validation bootstrap)"] = weights.drop(columns=["order"])
        cands = AG.pool_candidates(sel, pools, sel_keys["offline"], sel_keys["online"])
        if not cands.empty:
            tables["H1 pool candidates (validation scores)"] = cands.groupby(
                ["family", "pool", "method", "checkpoint"]).agg(
                offline=("offline", "mean"), online=("online", "mean"), n_seeds=("seed", "nunique")).reset_index()

    # H2 - matched intervention
    h2 = AG.h2_effects(C, protocol["primary"]["h2_metric"])
    for col in protocol["primary"]["h1_secondary"]:
        if not C.empty and col in C.columns and C[col].notna().any():
            h2 = pd.concat([h2, AG.h2_effects(C[C[col].notna()], col)], ignore_index=True)
    if not h2.empty:
        h2s = AG.summarise_effects(h2, ["family", "method", "split", "branch", "metric"], protocol=protocol)
        # Holm applies to the predeclared H2 test only: treatment vs control on the primary metric/split.
        is_test = (h2s.branch == "explore_retain") & (h2s.metric == protocol["primary"]["h2_metric"])
        tested = _holm(h2s[is_test], stats_cfg["holm_families"]["H2"], primary)
        h2s["holm_p"] = np.nan
        h2s.loc[tested.index, "holm_p"] = tested["holm_p"]
        tables["H2 intervention effects vs control"] = h2s
    for name, table in tables.items():
        slug = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
        table.to_csv(out / f"{slug}.csv", index=False)
