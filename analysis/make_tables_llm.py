"""Appendix tables for the LLM study: per-model zoo results, the full selector comparison and LLM H5.

Reads the final analysis tables (`icrl llm analyze --experiments zoo e2_eval heldout --phase final`) and the
per-task files under `runs/{zoo,heldout,e2_eval}`, prints the numbers the paper quotes and writes LaTeX bodies
to `tables/`.

    python analysis/make_tables_llm.py [--runs runs] [--out tables]

H5 (preregistered secondary, `protocol/llm/protocol.yaml: h5_probe`) is not emitted by `icrl llm analyze`; it is
computed here as the Spearman rho between each e2 candidate's mean validation own-action drop (S5) and its mean
online test loss at q = 0.5, within each seed and environment, with a t interval over the three seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from finetuned_pool import analysis_tables, e2_dir

ENVS = ("clinic", "faultloc", "text_bandit", "clinic_heldout")
ENV_TEX = {"clinic": "clinic", "faultloc": "faultloc", "text_bandit": "text bandit", "clinic_heldout": "vet clinic"}
MODELS = {  # name: (label, size in B, pool)
    "qwen3-0.6b": ("Qwen3 0.6B", 0.6, "zoo"), "qwen3-1.7b": ("Qwen3 1.7B", 1.7, "zoo"),
    "qwen3-4b": ("Qwen3 4B", 4, "zoo"), "qwen3-8b": ("Qwen3 8B", 8, "zoo"), "qwen3-14b": ("Qwen3 14B", 14, "zoo"),
    "gemma3-1b": ("Gemma 3 1B", 1, "zoo"), "gemma3-4b": ("Gemma 3 4B", 4, "zoo"),
    "gemma3-12b": ("Gemma 3 12B", 12, "zoo"),
    "llama3.2-3b": ("Llama 3.2 3B", 3, "zoo"), "llama3.1-8b": ("Llama 3.1 8B", 8, "zoo"),
    "phi4-mini": ("Phi-4-mini 3.8B", 3.8, "zoo"), "phi4": ("Phi-4 14B", 14, "zoo"),
    "olmo3-7b-sft": ("OLMo 3 7B SFT", 7, "zoo"), "olmo3-7b-dpo": ("OLMo 3 7B DPO", 7, "zoo"),
    "olmo3-7b-instruct": ("OLMo 3 7B Instruct", 7, "zoo"),
    "olmo2-7b-sft": ("OLMo 2 7B SFT", 7, "olmo2_stages"), "olmo2-7b-dpo": ("OLMo 2 7B DPO", 7, "olmo2_stages"),
    "olmo2-7b-instruct": ("OLMo 2 7B Instruct", 7, "olmo2_stages"),
}
SELECTORS = {
    "S1_offline_curve": "S1 supplied history, curve", "S1_offline_full": "S1 supplied history, full length",
    "S2_demo_nll": "S2 demonstration NLL", "S3_fullinfo": "S3 full-information QA",
    "S4_online_pilot": "S4 short online pilot", "S5_own_action": "S5 own-action drop",
    "S5_explore_after_trap": "S5 non-exploration after trap", "S5_belief_entropy": "S5 belief entropy",
    "oracle_online": "Online (all validation tasks)",
}


def run_dir(runs: Path, name: str, env: str) -> Path:
    if env == "clinic_heldout" or MODELS[name][2] == "olmo2_stages":
        return runs / "heldout" / name / env / "final"
    return runs / "zoo" / name / env / "final"


def per_model(runs: Path, tables: Path) -> pd.DataFrame:
    use = pd.read_csv(tables / "use_scores.csv")
    w = pd.read_csv(tables / "pick_weights.csv")
    rows = []
    for name, (label, size, pool) in MODELS.items():
        for env in ENVS:
            d = run_dir(runs, name, env)
            if not (d / "valid.csv.gz").exists():
                continue
            v = pd.read_csv(d / "valid.csv.gz")
            t = pd.read_csv(d / "online_test_q50.csv.gz")
            u = use[(use.candidate == name) & (use.env == env) & (use.pool == pool)].use_score
            picks = w[(w.pool == pool) & (w.env == env) & (w.candidate == name) & w.plain_pick].selector
            rows.append({"model": name, "label": label, "size": size, "pool": pool, "env": env,
                         "use": float(u.iloc[0]) if len(u) else np.nan,
                         "offline": v.offline_curve.mean(), "online_valid": v.online_terminal_loss.mean(),
                         "online_test": t.terminal_loss.mean(),
                         "info_share": (t.n_informative / (t.n_informative + t.n_trap)).mean(),
                         "off_pick": "S1_offline_curve" in set(picks), "on_pick": "oracle_online" in set(picks)})
    return pd.DataFrame(rows)


def fmt(x: float, bold: bool = False) -> str:
    s = "--" if not np.isfinite(x) else (f"$-${abs(x):.2f}" if x < 0 else f"{x:.2f}")
    return rf"\textbf{{{s}}}" if bold else s


def tex_models(df: pd.DataFrame) -> str:
    lines = []
    for pool in ("zoo", "olmo2_stages"):
        if pool == "olmo2_stages":
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{13}{@{}l}{\emph{Held-out OLMo~2 stage pool (E5 only, its own selection group)}} \\")
        for name in [m for m, (_, _, p) in MODELS.items() if p == pool]:
            cells = [MODELS[name][0]]
            for env in ENVS:
                r = df[(df.model == name) & (df.env == env)]
                if r.empty:
                    cells += ["--"] * 3
                    continue
                r = r.iloc[0]
                cells += [fmt(r.use), fmt(r.offline, r.off_pick), fmt(r.online_test, r.on_pick)]
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


PART = {"S1_offline_curve": "S1", "S1_offline_full": "S1", "S2_demo_nll": "S2", "S3_fullinfo": "S3",
        "S4_online_pilot": "S4", "S5_own_action": "S5", "S5_explore_after_trap": "S5",
        "S5_belief_entropy": "S5", "oracle_online": "oracle"}


def selector_cost(tables: Path) -> pd.DataFrame:
    """Validation cost of each selector's measurement relative to full online play (e2 + zoo, all envs).

    S1's lengths and the three S5 probes are measured in one pass each, so selectors sharing a part share its cost.
    """
    c = pd.read_csv(tables / "cost_by_part.csv")
    c = c[c.pool.isin(["e2", "zoo"])].groupby("part")[["seconds", "prompt_tokens"]].sum()
    return c.div(c.loc["oracle"]).reindex(set(PART.values()))


def tex_selectors(tables: Path) -> tuple[str, pd.DataFrame]:
    s = pd.read_csv(tables / "selection_outcomes.csv")
    s = s[s.split == "test_q50"]
    g = s.groupby(["pool", "env", "selector"]).selection_regret.mean().unstack(["pool", "env"])
    cols = [("e2", e) for e in ENVS[:3]] + [("zoo", e) for e in ENVS]
    g = g.reindex(index=list(SELECTORS), columns=cols)
    cost = selector_cost(tables)
    lines = []
    for sel, label in SELECTORS.items():
        if sel == "oracle_online":
            lines.append(r"\midrule")
        c = cost.loc[PART[sel]]
        lines.append(label + " & " + f"{c.seconds:.2f} & {c.prompt_tokens:.2f} & "
                     + " & ".join(f"{x:.3f}" for x in g.loc[sel]) + r" \\")
    g.insert(0, "time", [cost.loc[PART[s_], "seconds"] for s_ in g.index])
    g.insert(1, "tokens", [cost.loc[PART[s_], "prompt_tokens"] for s_ in g.index])
    return "\n".join(lines) + "\n", g


def h5(runs: Path, tables: Path) -> pd.DataFrame:
    w = pd.read_csv(tables / "pick_weights.csv")
    w = w[(w.pool == "e2") & (w.selector == "S5_own_action")]
    rows = []
    for (env, group), g in w.groupby(["env", "group"]):
        test = [pd.read_csv(e2_dir(runs, c) / env / "final" / "online_test_q50.csv.gz").terminal_loss.mean()
                for c in g.candidate]
        rho = stats.spearmanr(g.score, test)[0]
        rows.append({"env": env, "seed": int(group), "rho": rho})
    return pd.DataFrame(rows)


def t_interval(x: np.ndarray) -> tuple[float, float, float, float]:
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    p = stats.ttest_1samp(x, 0.0, alternative="greater").pvalue
    return m, m - h, m + h, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("tables"))
    a = ap.parse_args()
    tables = analysis_tables(a.runs, "zoo", "e2_eval", "heldout")
    a.out.mkdir(parents=True, exist_ok=True)

    df = per_model(a.runs, tables)
    (a.out / "zoo_models.tex").write_text(tex_models(df))
    df.to_csv(a.out / "zoo_models.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))

    z = df[df.pool == "zoo"]
    print("\nSpearman(size, online test loss) within the zoo, and within Qwen3:")
    for env in ENVS:
        e = z[z.env == env]
        q = e[e.model.str.startswith("qwen3")]
        print(f"  {env:15s} zoo rho {stats.spearmanr(e['size'], e.online_test)[0]:+.2f}  "
              f"qwen3 rho {stats.spearmanr(q['size'], q.online_test)[0]:+.2f}  "
              f"best online {e.loc[e.online_test.idxmin(), 'model']} {e.online_test.min():.3f}  "
              f"worst {e.loc[e.online_test.idxmax(), 'model']} {e.online_test.max():.3f}")

    body, g = tex_selectors(tables)
    (a.out / "selectors.tex").write_text(body)
    print("\nMean test selection regret at q = 0.5:\n", g.round(3).to_string())

    h = h5(a.runs, tables)
    h.to_csv(a.out / "h5_llm.csv", index=False)
    print("\nLLM H5 (Spearman rho, own-action drop vs online test loss, q = 0.5):")
    for env, e in h.groupby("env"):
        m, lo, hi, p = t_interval(e.rho.to_numpy())
        print(f"  {env:12s} seeds {np.round(e.rho.to_numpy(), 2)}  mean {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  p {p:.3f}")
    m, lo, hi, p = t_interval(h.groupby("seed").rho.mean().to_numpy())
    print(f"  all envs (seed means) mean {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  p {p:.3f}")


if __name__ == "__main__":
    main()
