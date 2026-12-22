"""Rows of the appendix pick-stability table (all pools) from tables/stability/groups.csv; run from paper/workshop after
analyze_stability.py. Writes tables/stability/summary.tex, pasted into main.tex (2026-11-18 review)."""
from pathlib import Path
import pandas as pd

TAB = Path(__file__).resolve().parents[1] / "tables" / "stability"
d = pd.read_csv(TAB / "groups.csv")
NAME = {("DPT", "darkroom"): "DPT Dark Room", ("DPT", "bandit"): "DPT bandit",
        ("FT", "faultloc"): "FT \\env{faultloc}", ("FT", "clinic"): "FT \\env{clinic}", ("FT", "text_bandit"): "FT \\env{text bandit}",
        ("open", "faultloc"): "Open \\env{faultloc}", ("open", "clinic"): "Open \\env{clinic}", ("open", "text_bandit"): "Open \\env{text bandit}",
        ("BoxingGym", "death_process"): "Box.\\ \\env{death process}", ("BoxingGym", "dugongs"): "Box.\\ \\env{dugongs}",
        ("BoxingGym", "peregrines"): "Box.\\ \\env{peregrines}",
        ("DW", "xp_phi4"): "DW runs of Phi-4", ("DW", "xp_gemma3-12b"): "DW runs of Gemma~3 12B",
        ("DW", "xp_qwen3-14b"): "DW runs of Qwen3 14B", ("DW", "xp_qwen3-32b-fp8"): "DW runs of Qwen3 32B",
        ("DW", "expert"): "DW expert", ("DW", "expert_noisy"): "DW noisy expert"}
rows = []
for (pool, env), g in d.groupby(["pool", "env"], sort=False):
    def f(x):
        t = f"{x:.2f}"
        return "$-$" + t[1:] if t.startswith("-") else t

    def rng(c):
        if len(g) == 1:
            return f(g[c].iloc[0])
        return f"{f(g[c].mean())} ({f(g[c].min())}--{f(g[c].max())})"
    rel = rng("rel_rank")
    rows.append(f"{NAME[(pool, env)]} & {len(g)} & {rel} & {rng('top1_off')} & {rng('top3_off')} & {rng('fail_off')} \\\\")
open(TAB / "summary.tex", "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("\n".join(rows))
