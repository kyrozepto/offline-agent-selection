"""DiscoveryWorld figure and number log for the workshop paper (Section 6, Appendix G).

    python analysis/make_figures_dw.py [runs/dw/main]      # from the repository root

Reads the locked analysis outputs of `python -m icrl_misrank.dw.analysis test` (protocol/discoveryworld/PROTOCOL.md,
lock d63d3beef788, picks committed in 214feb8): `candidates.csv`, `test_results.csv`, `test_secondary.csv`,
`instruments.csv`, `compute.csv` and `test_summary.json`. Writes `figures/fig_dw.pdf` and `tables/dw_log.txt`, the
source of every DiscoveryWorld number in the paper. CPU only.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import GRID, INK, INK2, apply_style, outside_legend, panel_title, sentence_case  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "dw" / "main"
NAVY, MAG, ORANGE = "#1f3f73", "#b0256f", "#eb6834"
BLUE, AQUA, VIOLET, GREY = "#2a78d6", "#1baf7a", "#8a6fd1", "#8d8c88"
MODELS = [("phi4", "Phi-4 14B", VIOLET), ("gemma3-12b", "Gemma 3 12B", AQUA),
          ("qwen3-14b", "Qwen3 14B", BLUE), ("qwen3-32b-fp8", "Qwen3 32B", NAVY)]
MCOL = {m: c for m, _, c in MODELS}
HARNESS = [("react", "^"), ("notes", "s"), ("plan", "o")]
HMARK = dict(HARNESS)
XP = ["xp_phi4", "xp_gemma3-12b", "xp_qwen3-14b", "xp_qwen3-32b-fp8"]
HIST_LABEL = {"xp_phi4": "Phi-4 runs", "xp_gemma3-12b": "Gemma runs", "xp_qwen3-14b": "Qwen 14B runs",
              "xp_qwen3-32b-fp8": "Qwen 32B runs", "expert": "expert", "expert_noisy": "noisy expert"}


def scatter(ax, c: pd.DataFrame, xcol: str, picks: list[str], online_pick: str) -> None:
    for r in c.itertuples():
        m, h = r.candidate.split("|")
        ax.scatter(1 - getattr(r, xcol), 1 - r.progress, s=26, marker=HMARK[h], color=MCOL[m], alpha=0.9,
                   linewidths=0.35, edgecolors="white", zorder=3)
    on = c.set_index("candidate").loc[online_pick]
    ax.scatter(1 - on[xcol], 1 - on.progress, s=90, marker="s", facecolors="none", edgecolors=INK, linewidths=0.85,
               zorder=4)
    for p in picks:
        r = c.set_index("candidate").loc[p]
        ax.scatter(1 - r[xcol], 1 - r.progress, s=80, facecolors="none", edgecolors=INK, linewidths=0.85, zorder=4)
    ax.set_ylabel("online loss, 1 $-$ progress (test)")
    ax.set_ylim(0.45, 1.03)
    ax.grid(True, color=GRID, linewidth=0.4)


def main() -> None:
    apply_style()
    c = pd.read_csv(ROOT / "candidates.csv")
    res = pd.read_csv(ROOT / "test_results.csv").set_index("logger")
    sec = pd.read_csv(ROOT / "test_secondary.csv").set_index("logger")
    inst = pd.read_csv(ROOT / "instruments.csv")
    comp = pd.read_csv(ROOT / "compute.csv")
    s = json.loads((ROOT / "test_summary.json").read_text())
    picks = json.loads((ROOT / "picks.json").read_text())
    c["offline_xp_mean"] = c[[f"offline_{h}" for h in XP]].mean(axis=1)
    online_pick = s["online_pick"][0]

    fig = plt.figure(figsize=(6.9, 2.3), layout="constrained")
    # 2026-11-18: (a, b) and (c) get their own legends, each above its panels
    sub_ab, sub_c = fig.subfigures(1, 2, width_ratios=[2, 1.32], wspace=0.04)
    a, b = sub_ab.subplots(1, 2)
    # (c) 2026-11-18 presentation pass: one row per offline history, reliability and validity side by side with
    # their own CIs, instead of crossed 2-D error bars with labels floating over them.
    d_rel, d_tau = sub_c.subplots(1, 2, sharey=True, gridspec_kw=dict(wspace=0.06))
    ci = c.set_index("candidate")

    scatter(a, c, "offline_expert_noisy", [res.loc["expert_noisy", "pick"]], online_pick)
    panel_title(a, "a", "noisy expert histories")
    a.set_xlabel("offline loss, 1 $-$ accuracy (test)")
    a.set_xlim(0.0, 0.32)
    off = ci.loc[res.loc["expert_noisy", "pick"]]
    on = ci.loc[online_pick]
    a.annotate("offline pick", (1 - off.offline_expert_noisy, 1 - off.progress), xytext=(0, -9),
               textcoords="offset points", fontsize=5.8, color=INK, ha="center", va="top")
    a.annotate("online pick", (1 - on.offline_expert_noisy, 1 - on.progress), xytext=(10, 0),
               textcoords="offset points", fontsize=5.8, color=INK, ha="left", va="center")

    xp_picks = sorted({res.loc[h, "pick"] for h in XP} - {online_pick})
    scatter(b, c, "offline_xp_mean", xp_picks, online_pick)
    panel_title(b, "b", "other agents' runs (mean of 4)")
    b.set_xlabel("offline loss, 1 $-$ accuracy (test)")
    b.set_xlim(0.45, 0.70)
    b.axvline(1 - s["chance"], color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    b.text(1 - s["chance"] - 0.004, 1.0, "chance", fontsize=5.6, color=INK2, ha="right", va="top")

    rows_c = ["expert", "expert_noisy"] + XP
    order = XP + ["expert", "expert_noisy"]        # row order of the number log (unchanged)
    labels = {**HIST_LABEL, "xp_qwen3-14b": "Qwen3 14B runs", "xp_qwen3-32b-fp8": "Qwen3 32B runs",
              "xp_gemma3-12b": "Gemma 3 runs"}
    ys = np.array([0, 1, 2.4, 3.4, 4.4, 5.4])            # a gap separates expert from cross-play histories
    for y, h in zip(ys, rows_c):
        r = res.loc[h]
        col = GREY if h in XP else (BLUE if h == "expert" else MAG)
        face = col if r.offline_informative_valid else "white"
        for ax, v, lo, hi in ((d_rel, r.reliability, r.reliability_lo, r.reliability_hi),
                              (d_tau, r.tau, r.tau_lo, r.tau_hi)):
            ax.plot([lo, hi], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
            ax.scatter([v], [y], s=22, color=col, facecolors=face, edgecolors=col, linewidths=0.9, zorder=3)
    rel_on = s["online_reliability_test"]["progress"]
    d_rel.axvline(rel_on, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    d_tau.axvline(0, color=INK2, lw=0.6, zorder=1)
    d_rel.set_yticks(ys, [labels[h] for h in rows_c])
    d_rel.set_ylim(ys[-1] + 0.6, -0.6)
    d_rel.tick_params(axis="y", length=0)
    d_tau.tick_params(axis="y", length=0, labelleft=False)
    d_rel.set_xlim(-0.05, 1.05)
    d_rel.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    d_tau.set_xlim(-0.6, 0.6)
    d_tau.set_xticks([-0.4, 0, 0.4], ["$-$0.4", "0", "0.4"])
    d_rel.set_xlabel("reliability")
    d_tau.set_xlabel(r"validity ($\tau$)")
    for ax in (d_rel, d_tau):
        ax.grid(True, axis="x", color=GRID, linewidth=0.4)
        ax.axhline(1.7, color=GRID, lw=0.6)
    d_tau.spines["left"].set_visible(False)
    panel_title(d_rel, "c", "reliability is not validity")

    keys = [Line2D([], [], marker="o", ls="", color=col, ms=4.2, label=lab) for _, lab, col in MODELS]
    keys += [Line2D([], [], marker=mk, ls="", color=INK2, ms=4.2, label={"react": "ReAct"}.get(h, h)) for h, mk in HARNESS]
    keys += [Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=6, label="offline pick"),
             Line2D([], [], marker="s", ls="", mfc="none", mec=INK, ms=6, label="online pick")]
    # 2026-11-18: (c) needs no legend (rows are named, the caption explains hollow markers). The (a, b) legend is a
    # figure legend at the upper left, so its reserved space spans the row and the three titles stay aligned.
    outside_legend(fig, keys, ncol=5, loc="outside upper left")
    out = HERE / "figures" / "fig_dw.pdf"
    sentence_case(fig).savefig(out)
    print("wrote", out)

    # number log
    L = []
    w = L.append
    try:                                                     # a repository-relative path: logs must not carry local paths
        where = ROOT.resolve().relative_to(HERE.resolve()).as_posix()
    except ValueError:
        where = ROOT.name
    w(f"DiscoveryWorld main study, lock {s.get('lock', picks['lock_sha256'][:12])}, read from {where}")
    w(f"primary outcome {s['primary_outcome']}, test tasks {s['n_test_tasks']}, candidates {len(s['candidates'])}")
    for o, e in picks["eligibility"].items():
        w(f"eligibility {o}: range {e['range']:.3f} p {e['p']:.4f} eligible {e['eligible']}")
    w(f"online pick {online_pick}, test loss {s['online_pick_test_loss']:.3f}, best test {s['best_test_candidate']}")
    w(f"online reliability (test) progress {rel_on:.2f}, success {s['online_reliability_test']['success']:.2f}")
    w("")
    w("logger | valid range p | informative | pick | excess [CI] | p_holm | label | regret | tau [CI] | rel [CI]")
    for h in order:
        r = res.loc[h]
        o = picks["offline"][h]
        w(f"{h} | {o['range']:.3f} p={o['range_p']:.4f} | {r.offline_informative_valid} | {r.pick} | "
          f"{r.excess:.3f} [{r.lo:.3f}, {r.hi:.3f}] | {r.p_holm:.4f} | {r.label} | {r.regret:.3f} | "
          f"{r.tau:.2f} [{r.tau_lo:.2f}, {r.tau_hi:.2f}] | {r.reliability:.2f} [{r.reliability_lo:.2f}, "
          f"{r.reliability_hi:.2f}]")
    w("")
    w("secondary (success): " + "; ".join(f"{h} {sec.loc[h, 'excess']:.3f} {sec.loc[h, 'label']}" for h in order))
    w("procedure level (joint bootstrap): " + "; ".join(
        f"{h} {v['excess']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] pos {v['share_positive']:.2f}"
        for h, v in s["procedure_level"].items()))
    w("mechanism (pick minus online pick): " + "; ".join(
        f"{h}: " + ", ".join(f"{k} {x['difference']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" for k, x in v.items())
        for h, v in s["mechanism_pick_minus_online_pick"].items()))
    w(f"pool tau: online loss vs missing evidence {s['mechanism_pool']['tau_online_loss_vs_missing_evidence']:.2f}, "
      f"vs offline expert loss {s['mechanism_pool']['tau_online_loss_vs_offline_expert_loss']:.2f}")
    w(f"adaptive replay regret: {s['adaptive_regret_replayed']}")
    w(f"offline accuracy (test, mean of 12): " + ", ".join(
        f"{h} {c['offline_' + h].mean():.3f}" for h in ["none"] + XP + ["expert_noisy", "expert"])
      + f", cross-play mean {c['offline_xp_mean'].mean():.3f}, chance {s['chance']}")
    for k, v in s["predictions"].items():
        w(f"{k}: {json.dumps(v)}")
    w(f"own history: {json.dumps(s['own_history'])}")
    w(f"replicates: {json.dumps(s['replicate_agreement'])}")
    tst = inst[inst.split == "test"]
    w("cross-play histories identifying the answer (test, mean over themes): " + ", ".join(
        f"{h} {tst[tst.logger == h].answer_identified.mean():.2f}" for h in XP))
    w(f"success range across candidates {c.success.min():.3f}-{c.success.max():.3f}; "
      f"progress {c.progress.min():.3f}-{c.progress.max():.3f}")
    unp = [v["offline_unparsed_rate"] for v in s["rates_test"].values()]
    w(f"offline unparsed rate {min(unp):.3f}-{max(unp):.3f}")
    w(f"GPU hours {comp.gpu_hours.sum():.2f} (total incl. loads {s['gpu_hours_total']:.2f}), "
      f"calls {comp.calls.sum()}, episodes/model {comp.episodes.iloc[0]}, gpu {comp.gpu.iloc[0]}, vllm {comp.vllm.iloc[0]}")
    log = HERE / "tables" / "dw_log.txt"
    log.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
