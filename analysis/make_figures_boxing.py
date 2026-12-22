"""BoxingGym zoo figure, tables and number log for the workshop paper (Section 6, Appendix F).

    python analysis/make_figures_boxing.py [runs/boxing/zoo]      # from the repository root

Reads the locked analysis outputs of `python -m icrl_misrank.boxing.analysis` (protocol/boxinggym/ZOO_PROTOCOL.md):
`eligibility.json`, `analysis/results.json`, `analysis/tasks_{valid,test}.csv` and the episode files (format gate,
timing). Writes `figures/fig_boxing.pdf`, `tables/boxing/*.csv` and `tables/boxing_log.txt`, the source of every
BoxingGym number in the paper.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import GRID, INK, INK2, apply_style, outside_legend, panel_title, sentence_case  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "boxing" / "zoo"
NAVY, MAG, ORANGE = "#1f3f73", "#b0256f", "#eb6834"
BLUE, AQUA, VIOLET = "#2a78d6", "#1baf7a", "#8a6fd1"
ENVS = ["death_process", "dugongs", "peregrines"]
ENV_TITLE = {"death_process": "death process", "dugongs": "dugongs", "peregrines": "peregrines"}
LABEL = {"qwen3-4b": "Qwen3 4B", "qwen3-8b": "Qwen3 8B", "qwen3-14b": "Qwen3 14B", "qwen3-32b-fp8": "Qwen3 32B",
         "gemma3-4b": "Gemma 3 4B", "gemma3-12b": "Gemma 3 12B", "llama3.2-3b": "Llama 3.2 3B",
         "llama3.1-8b": "Llama 3.1 8B", "phi4": "Phi-4 14B", "olmo3-7b-dpo": "OLMo 3 7B DPO",
         "olmo3-7b-sft": "OLMo 3 7B SFT", "olmo3-7b-instruct": "OLMo 3 7B Instruct"}
SIZE = {"qwen3-4b": 4, "qwen3-8b": 8, "qwen3-14b": 14, "qwen3-32b-fp8": 32, "gemma3-4b": 4, "gemma3-12b": 12,
        "llama3.2-3b": 3.2, "llama3.1-8b": 8, "phi4": 14, "olmo3-7b-dpo": 7, "olmo3-7b-sft": 7,
        "olmo3-7b-instruct": 7}
FAMILY = [("Qwen3", "qwen", "o", BLUE), ("Gemma 3", "gemma", "s", AQUA),
          ("Llama 3", "llama", "^", ORANGE), ("Phi-4", "phi", "D", VIOLET),
          ("OLMo 3", "olmo", "v", MAG)]
MARK = {prefix: mk for _, prefix, mk, _ in FAMILY}
FCOL = {prefix: col for _, prefix, _, col in FAMILY}


def marker(cand: str) -> str:
    return next(mk for prefix, mk in MARK.items() if cand.startswith(prefix))


def fcolor(cand: str) -> str:
    return next(col for prefix, col in FCOL.items() if cand.startswith(prefix))


def main() -> None:
    elig = json.loads((ROOT / "eligibility.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "analysis" / "results.json").read_text(encoding="utf-8"))
    tt = pd.read_csv(ROOT / "analysis" / "tasks_test.csv")
    tv = pd.read_csv(ROOT / "analysis" / "tasks_valid.csv")
    cands = elig["included"]
    out_t = HERE / "tables" / "boxing"
    out_t.mkdir(parents=True, exist_ok=True)
    log = []

    # ---- per-model table (pooled test tasks, eligible environments) ----
    rows = []
    for env in ENVS:
        info, r = elig["envs"][env], res["envs"][env]
        for c in info["candidates"]:
            d = tt[(tt.env == env) & (tt.candidate == c)]
            rows.append({"env": env, "candidate": c, "label": LABEL[c], "n_tasks": len(d),
                         "e_offline": d.e_offline.mean(), "e_online": d.e_online.mean(),
                         "e_shuffled": d.e_shuffled.mean(), "e_zero": d.e_zero.mean(),
                         "misread_online": d.misread_online.mean(), "missing": d.missing.mean(),
                         "B6": (d.e_offline - d.misread_online).mean(),
                         "pick_S1": c == info["pick_S1_offline"], "pick_online": c == info["pick_online"]})
    per = pd.DataFrame(rows)
    per.to_csv(out_t / "per_model_test.csv", index=False)

    # ---- format, tokens and GPU time per candidate (all 12 run) ----
    fmt = []
    for c in LABEL:
        d = ROOT / c
        gate = json.loads((d / "format_gate.json").read_text()) if (d / "format_gate.json").exists() else {}
        timing = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines()] if (d / "timing.jsonl").exists() else []
        v = tv[tv.candidate == c]
        fmt.append({"candidate": c, "label": LABEL[c], "included": c in cands, "gate_pass": gate.get("pass"),
                    "valid_reply": gate.get("valid_reply_rate"), "valid_design": gate.get("design_valid_rate"),
                    "parse": gate.get("answer_parse_rate"),
                    "gpu_h": sum(t["startup_s"] + t["episodes_s"] for t in timing) / 3600,
                    "tokens_online": v.tokens_online.mean() if len(v) else np.nan,
                    "tokens_offline": v.tokens_offline.mean() if len(v) else np.nan})
    fmt = pd.DataFrame(fmt)
    fmt.to_csv(out_t / "candidates.csv", index=False)
    inc = tv[tv.candidate.isin(cands) & tv.env.isin(ENVS)]
    cost_tok = inc.tokens_offline.sum() / inc.tokens_online.sum()
    log.append(f"GPU-h all 12 candidates (valid+test+test2, server start incl. download): {fmt.gpu_h.sum():.2f}")
    log.append(f"S1 cost = offline tokens / online tokens on validation, eligible envs, included: {cost_tok:.2f}")
    log.append("format: " + "; ".join(f"{r.label} {'pass' if r.gate_pass else 'FAIL'} "
                                       f"{r.valid_reply:.2f}/{r.valid_design:.2f}/{r.parse:.2f}"
                                       for r in fmt.itertuples() if r.valid_reply == r.valid_reply))

    # ---- summary per environment ----
    summ = []
    for env in ENVS + ["irt", "hyperbolic_temporal_discount", "location_finding"]:
        info, r = elig["envs"][env], res["envs"].get(env, {})
        row = {"env": env, "eligible": info["eligible"], "best_use": info["best_use"],
               "swap_logger_over_zero": info["swap_logger_over_zero"],
               "failed_rules": ",".join(k for k, ok in info["rules"].items() if not ok)}
        if "Z1" in r:
            z = r["Z1"]
            row.update(pick_S1=LABEL[z["pick_S1_offline"]], pick_online=LABEL[z["pick_online"]],
                       oracle=LABEL[z["oracle_test_best"]], excess=z["excess"], boot_lo=z["boot95"][0],
                       boot_hi=z["boot95"][1], sel_lo=z["boot95_with_selection"][0],
                       sel_hi=z["boot95_with_selection"][1], p=z["p_one_sided"], p_holm=z.get("p_holm"),
                       regret_S1=z["regret_S1"], tau=r["Z2"]["kendall_tau_offline_vs_online"],
                       tau_lo=r["Z2"]["tau_boot95"][0], tau_hi=r["Z2"]["tau_boot95"][1],
                       validity=r["Z2"]["validity_spearman_valid_S1_vs_test_online"],
                       reliability=r["Z2"]["reliability_split_half_offline"], cov=r["Z3"]["cov_U_D"],
                       kappa=r["Z3"]["kappa"], B4=r["B4_spearman_missing_D"], B5=r["B5_share_above_0"],
                       B6=r["B6_share_above_0"])
            if env in res.get("adaptive", {}):
                a = res["adaptive"][env]
                row.update(sh10=a["successive halving @10%"], sh25=a["successive halving @25%"],
                           uni10=a["uniform @10%"], lucb10=a["LUCB @10%"])
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out_t / "summary.csv", index=False)
    for row in summ.itertuples():
        log.append(f"{row.env}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                             for k, v in row._asdict().items() if k not in ("Index", "env")))
    for env in ENVS:
        p = per[per.env == env]
        log.append(f"{env} means over models: misread_online {p.misread_online.mean():.2f}, missing "
                   f"{p.missing.mean():+.2f}, max missing {p.missing.max():+.2f} ({p.loc[p.missing.idxmax(), 'label']})")
        log.append(f"{env} per model: " + "; ".join(f"{r.label} off {r.e_offline:.2f} on {r.e_online:.2f} "
                                                   f"miss {r.missing:+.2f} B6 {r.B6:+.2f}"
                                                   for r in p.sort_values("e_online").itertuples()))
    log.append(f"test splits: {res['test_splits']} ({res.get('test_splits_rule')})")

    # ---- Appendix F table: every candidate run, format gate, cost, pooled test ratios ----
    tex = []
    order = ["qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma3-4b", "gemma3-12b", "llama3.2-3b",
             "llama3.1-8b", "phi4", "olmo3-7b-sft", "olmo3-7b-dpo", "olmo3-7b-instruct"]
    for c in order:
        f = fmt.set_index("candidate").loc[c]
        cells = [LABEL[c], f"{f.valid_reply:.2f}/{f.valid_design:.2f}/{f.parse:.2f}" + ("" if f.gate_pass else "$^\\dagger$"),
                 f"{f.tokens_online / 1e3:.1f}", f"{f.tokens_offline / 1e3:.1f}", f"{f.gpu_h:.2f}"]
        for env in ENVS:
            r = per[(per.env == env) & (per.candidate == c)]
            if len(r):
                r = r.iloc[0]
                best_on = per[per.env == env].e_online.min()            # the test oracle: regret is measured to it
                off = f"\\textbf{{{r.e_offline:.2f}}}" if r.pick_S1 else f"{r.e_offline:.2f}"
                on = f"{r.e_online:.2f}"
                if r.e_online == best_on:
                    on = f"\\underline{{{on}}}"
                if r.pick_online:
                    on = f"\\textbf{{{on}}}"
                cells += [off, on]
            else:
                cells += ["--", "--"]
        tex.append(" & ".join(cells) + " \\\\")
    (out_t / "per_model.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (HERE / "tables" / "boxing_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))

    # ---- figure ----
    apply_style()
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 8})   # 2026-11-18 review: larger type
    fig = plt.figure(figsize=(6.9, 2.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.03, hspace=0.02)
    # 2026-11-18: (a-c) and (d) get their own legends, each above its panels, with a gap between the two groups
    left, right = fig.subfigures(1, 2, width_ratios=[3, 1.12], wspace=0.04)
    axes = list(left.subplots(1, 3)) + [right.subplots()]
    for k, env in enumerate(ENVS):
        ax, p, z = axes[k], per[per.env == env], res["envs"][env]["Z1"]
        lo = min(p.e_offline.min(), p.e_online.min())
        hi = max(p.e_offline.max(), p.e_online.max())
        pad = 0.12 * (hi - lo)
        lim0, lim1 = lo - pad, hi + pad
        # Subtle shading below diagonal (online < offline: reads own experiments better)
        ax.fill_between([lim0, lim1], [lim0, lim0], [lim0, lim1], color="#eef6f3", alpha=0.55, zorder=0)
        ax.plot([lim0, lim1], [lim0, lim1], color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=1)
        for r in p.itertuples():
            ax.scatter(r.e_offline, r.e_online, s=10 + 1.7 * SIZE[r.candidate], marker=marker(r.candidate),
                       color=fcolor(r.candidate), alpha=0.88, linewidths=0.35, edgecolors="white", zorder=3)
        s1 = p[p.pick_S1].iloc[0]
        on = p[p.pick_online].iloc[0]
        if s1.candidate == on.candidate:
            ax.scatter(s1.e_offline, s1.e_online, s=62, facecolors="none", edgecolors=INK, linewidths=0.85, zorder=4)
            ax.scatter(on.e_offline, on.e_online, s=82, marker="s", facecolors="none", edgecolors=INK, linewidths=0.85,
                       zorder=4)
        else:
            ax.scatter(s1.e_offline, s1.e_online, s=75, facecolors="none", edgecolors=INK, linewidths=0.85, zorder=4)
            ax.scatter(on.e_offline, on.e_online, s=68, marker="s", facecolors="none", edgecolors=INK, linewidths=0.85,
                       zorder=4)

        if env == "death_process":
            ax.annotate(s1.label, (s1.e_offline, s1.e_online), xytext=(12, -12), textcoords="offset points",
                        fontsize=7.5, color=INK, fontweight="bold", ha="left", va="top",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.45, shrinkA=0, shrinkB=4))
        elif env == "dugongs":
            # both labels in the empty region below the diagonal, stacked, with leader lines
            ax.annotate(on.label, (on.e_offline, on.e_online), xytext=(22, -3), textcoords="offset points",
                        fontsize=7.5, color=INK, fontweight="bold", ha="left", va="center",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.45, shrinkA=0, shrinkB=4))
            ax.annotate(s1.label, (s1.e_offline, s1.e_online), xytext=(22, -15), textcoords="offset points",
                        fontsize=7.5, color=INK, fontweight="bold", ha="left", va="center",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.45, shrinkA=0, shrinkB=5))
        elif env == "peregrines":
            ax.annotate(s1.label, (s1.e_offline, s1.e_online), xytext=(-4, 14), textcoords="offset points",
                        fontsize=7.5, color=INK, fontweight="bold", ha="left", va="bottom",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.45, shrinkA=0, shrinkB=4))
            ax.annotate(on.label, (on.e_offline, on.e_online), xytext=(7, 0), textcoords="offset points",
                        fontsize=7.5, color=INK, fontweight="bold", ha="left", va="center")
            q14 = p[p.candidate == "qwen3-14b"].iloc[0]
            ax.annotate(q14.label, (q14.e_offline, q14.e_online), xytext=(0, 7), textcoords="offset points",
                        fontsize=7.5, color=INK2, ha="center", va="bottom")

        ax.set_xlim(lim0, lim1)
        ax.set_ylim(lim0, lim1)
        ax.set_box_aspect(1)
        ax.grid(True, color=GRID, linewidth=0.4)
        panel_title(ax, "abc"[k], ENV_TITLE[env])
        ax.title.set_fontsize(9)
        ax.set_xlabel("offline (supplied data)")
        if k == 0:
            ax.set_ylabel("online (own data)")

    d = axes[3]
    x = np.arange(len(ENVS))
    w = 0.36
    mis = [per[per.env == e].misread_online.mean() for e in ENVS]
    miss = [per[per.env == e].missing.mean() for e in ENVS]
    mis_sem = [per[per.env == e].misread_online.std(ddof=1) / np.sqrt(len(per[per.env == e])) for e in ENVS]
    miss_sem = [per[per.env == e].missing.std(ddof=1) / np.sqrt(len(per[per.env == e])) for e in ENVS]
    d.bar(x - w / 2, mis, w * 0.92, color=MAG, edgecolor="white", linewidth=0.35, zorder=3)
    d.bar(x + w / 2, miss, w * 0.92, color=ORANGE, edgecolor="white", linewidth=0.35, zorder=3)
    d.errorbar(x - w / 2, mis, yerr=mis_sem, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=4)
    d.errorbar(x + w / 2, miss, yerr=miss_sem, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=4)
    rng = np.random.default_rng(0)
    for i, e in enumerate(ENVS):
        p = per[per.env == e]
        for col, off in (("misread_online", -w / 2), ("missing", w / 2)):
            d.scatter(i + off + rng.uniform(-0.07, 0.07, len(p)), p[col], s=6,
                      facecolors="white", edgecolors=INK, linewidths=0.4, zorder=5)
        y_txt = 0.20 if e != "dugongs" else 0.16
        d.text(i - w / 2, y_txt, f"{mis[i]:.1f}", ha="center", va="center",
               fontsize=7, color="white", fontweight="bold", zorder=6)
    d.axhline(0, color=INK2, linewidth=0.6)
    d.set_xticks(x, [ENV_TITLE[e].replace(" ", "\n") for e in ENVS], fontsize=7.5)
    d.set_ylim(-0.35, 5.2)
    d.set_box_aspect(1)
    d.grid(True, axis="y", color=GRID, linewidth=0.4)
    d.set_ylabel("log error ratio")
    panel_title(d, "d", "online error split")
    d.title.set_fontsize(9)
    keys = [Line2D([], [], marker=mk, ls="", color=col, ms=5, label=fam) for fam, _, mk, col in FAMILY]
    keys += [Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=6, label="offline pick"),
             Line2D([], [], marker="s", ls="", mfc="none", mec=INK, ms=6, label="online pick"),
             Line2D([], [], color=INK2, lw=0.7, ls=(0, (2, 2)), label="equal loss")]
    keys_d = [Patch(color=MAG, label="misread"), Patch(color=ORANGE, label="missing"),
              Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=3.5, label="one model")]
    for sub, k, ncol in ((left, keys, 4), (right, keys_d, 2)):
        leg = outside_legend(sub, k, ncol=ncol)
        for t in leg.get_texts():
            t.set_fontsize(8)
    out = HERE / "figures" / "fig_boxing.pdf"
    sentence_case(fig).savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
