"""Figure 1 (teaser) and the Section 7 online-check figure, both column width with panels stacked in two rows, from
already computed tables.

    python analysis/plot_selection.py   # from the repository root, after analyze_cost_and_prior.py
                                                           # (--dpt), make_figures_boxing.py, analyze_instrument.py
                                                           # and analyze_logger_sweep.py

Writes figures/fig_teaser.pdf: (b) the nine Dark Room DPT candidates, offline score against online loss on validation
tasks at q = 0.5, averaged over five seeds (tables/review/dpt_pool_terminal.csv); (a) BoxingGym peregrines, ten models
on the 60 test tasks (tables/boxing/per_model_test.csv). Circles mark the offline pick and squares the online pick of
the seed-averaged pool in (b) and the validation picks in (a).

Writes figures/fig_online_check.pdf: the logger sweep (reliability against validity) and the replayed online check in
fine-tuned faultloc, i.e. panels (c) and (d) of the former hero figure.
"""
from __future__ import annotations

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
from plot_helpers import RECIPE, panel_cost, panel_logger, picks  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "tables"


def min_font(fig, size=7.2):
    """2026-11-18 review (print size): raise every text in the figure to at least `size` pt (column-width figures)."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        if t.get_text().strip() and t.get_fontsize() < size:
            t.set_fontsize(size)
    return fig


def panel_darkroom_means(ax, letter="b"):
    d = pd.read_csv(TABLES / "review/dpt_pool_terminal.csv")
    d = d[d.family == "darkroom"]
    for method, g in d.groupby("method"):
        ax.scatter(g.offline, g.online, s=18, color=RECIPE[method][1], alpha=0.9, linewidths=0.4, edgecolors="white",
                   zorder=3)
    o, n = d.loc[d.offline.idxmin()], d.loc[d.online.idxmin()]
    picks(ax, [o.offline], [o.online], [n.offline], [n.online])
    ax.annotate("best offline,\nworst online", (o.offline, o.online), xytext=(7, -5), textcoords="offset points",
                fontsize=6.5, color=INK, va="top")
    ax.set_xscale("log")
    ax.axhline(0.5, color=INK2, lw=0.7, ls=":", zorder=1)
    ax.set_ylim(-0.03, 0.60)
    ax.set_xlabel("offline loss (log)")
    ax.set_ylabel("online loss")
    panel_title(ax, letter, "Dark Room DPT")
    return [Line2D([], [], marker="o", ls="", ms=3.5, color=c, label=lab) for lab, c in RECIPE.values()]


def panel_peregrines(ax, letter="a"):
    d = pd.read_csv(TABLES / "boxing/per_model_test.csv")
    d = d[d.env == "peregrines"].set_index("label")
    ax.scatter(d.e_offline, d.e_online, s=16, color=INK2, alpha=0.75, linewidths=0.4, edgecolors="white", zorder=3)
    o, n = d[d.pick_S1].iloc[0], d[d.pick_online].iloc[0]
    picks(ax, [o.e_offline], [o.e_online], [n.e_offline], [n.e_online])
    best = d.loc[d.e_offline.idxmin()]
    ax.annotate("Qwen3 32B", (o.e_offline, o.e_online), xytext=(6, 2), textcoords="offset points", fontsize=6.5,
                color=INK)
    ax.annotate("Qwen3 14B", (best.e_offline, best.e_online), xytext=(5, -1), textcoords="offset points", fontsize=6.5,
                color="0.55")  # best offline test score, not the validation pick (2026-11-17 review, R7)
    ax.annotate("Phi-4", (n.e_offline, n.e_online), xytext=(7, 0), textcoords="offset points", fontsize=6.5,
                color=INK, va="center")
    ax.margins(x=0.08, y=0.10)
    ax.set_xlabel("offline log-error ratio")
    ax.set_ylabel("online log-error ratio")
    panel_title(ax, letter, "BoxingGym peregrines")


def teaser():
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.85), layout="constrained")
    panel_peregrines(axes[0])          # the benchmark leads (2026-11-17), Dark Room is the constructed case
    keys = panel_darkroom_means(axes[1])
    pick_keys = [Line2D([], [], marker="o", mfc="none", mec=INK, ls="", ms=4.5, label="offline pick"),
                 Line2D([], [], marker="s", mfc="none", mec=INK, ls="", ms=4.5, label="online pick")]
    for ax in axes:                     # same light grid as the other data figures
        ax.grid(True, color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
        if ax.get_xscale() == "log":    # fainter lines at 2-9 x each decade show the log spacing
            ax.grid(True, which="minor", axis="x", color=GRID, linewidth=0.25, alpha=0.7)
    outside_legend(fig, pick_keys, ncol=2)
    # recipe colours belong to panel (b) only: one row below it, outside the axes (2026-11-18)
    fig.legend(handles=keys, loc="outside lower center", ncol=3, frameon=False, fontsize=7.2,
               handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
    min_font(sentence_case(fig)).savefig(HERE / "figures" / "fig_teaser.pdf")
    plt.close(fig)


def logger_strips():
    """Fig. 7a (2026-11-18 presentation pass): one row per logger, with split-half reliability, Kendall tau with
    online test loss and the offline pick's excess side by side. Seeds are small dots, the mean a large marker,
    and the excess carries its bootstrap 95% CI (logger_sweep summary). Replaces the labelled reliability-tau
    scatter, whose labels crowded near reliability 1."""
    from plot_helpers import BLUE, EXTENDED, LOGGER_NAME, MAG
    folder = TABLES / ("logger_sweep_e2ext" if EXTENDED else "logger_sweep")
    summ = pd.read_csv(folder / "summary.csv")
    per = pd.read_csv(folder / "per_group.csv")
    summ, per = summ[summ.score == "curve"], per[per.score == "curve"]
    rows = [("darkroom", "search"), ("darkroom", "random"), ("darkroom", "qlearner"), ("darkroom", "mix"),
            ("faultloc", "uniform"), ("faultloc", "greedy"), ("faultloc", "mix"), ("faultloc", "infogain")]
    ys = [0, 1, 2, 3, 5, 6, 7, 8]                      # a header row separates the two environments
    fig = plt.figure(figsize=(3.35, 1.75), layout="constrained")
    axes = fig.add_gridspec(1, 3, wspace=0.04).subplots(sharey=True)
    cols = [("reliability", "reliability", (0.70, 1.02), [0.75, 1.0]),
            ("kendall_tau", r"validity ($\tau$)", (-0.55, 0.95), [-0.4, 0, 0.4, 0.8]),
            ("excess", "online gap", (-0.06, 0.6), [0, 0.25, 0.5])]
    for y, (env, logger) in zip(ys, rows):
        colour = BLUE if env == "darkroom" else MAG
        s = summ[(summ.env == env) & (summ.logger == logger)].iloc[0]
        p = per[(per.env == env) & (per.logger == logger)]
        for ax, (col, _, _, _) in zip(axes, cols):
            ax.scatter(p[col], np.full(len(p), y), s=5, color=colour, alpha=0.35, linewidths=0, zorder=2)
            if col == "excess":
                ax.plot([s.lo, s.hi], [y, y], color=colour, lw=1.0, solid_capstyle="butt", zorder=3)
            mean = s[{"kendall_tau": "kendall_tau"}.get(col, col)]
            ax.scatter([mean], [y], s=20, color=colour, edgecolors="white", linewidths=0.5, zorder=4)
    for ax, (col, label, lim, ticks) in zip(axes, cols):
        ax.set_xlim(*lim)
        ax.set_xticks(ticks, [f"{t:g}".replace("-", "$-$") for t in ticks])
        ax.set_xlabel(label)
        ax.grid(True, axis="x", color=GRID, linewidth=0.4)
        ax.axhline(3.6, color=GRID, lw=0.6)
        ax.tick_params(axis="y", length=0)
    axes[1].axvline(0, color=INK2, lw=0.6, zorder=1)
    axes[2].axvline(0.10, color=INK2, lw=0.6, ls=(0, (1, 2)), zorder=1)
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(ys, [LOGGER_NAME[lg] for _, lg in rows])
    axes[0].set_ylim(ys[-1] + 0.6, -1.4)
    axes[0].text(-0.03, -0.85, "Dark Room", transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=7.2, color=BLUE, fontweight="bold")
    axes[0].text(-0.03, 4.2, "faultloc", transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=7.2, color=MAG, fontweight="bold", style="italic")
    min_font(sentence_case(fig)).savefig(HERE / "figures" / "fig_online_check.pdf")
    plt.close(fig)


def online_check():
    """2026-11-18 review (page budget): the logger panel stays in the main text (fig_online_check.pdf) and the
    replayed online check moves to the appendix as its own figure (fig_online_cost.pdf)."""
    logger_strips()
    fig, ax = plt.subplots(1, 1, figsize=(3.35, 1.7), layout="constrained")
    keys2 = panel_cost(ax, letter="b")
    ax.set_title("")
    ax.grid(True, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    outside_legend(fig, keys2, ncol=3)
    min_font(sentence_case(fig)).savefig(HERE / "figures" / "fig_online_cost.pdf")
    plt.close(fig)


if __name__ == "__main__":
    apply_style()
    teaser()
    online_check()
