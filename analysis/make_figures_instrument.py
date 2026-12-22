"""Figures for the instrument analyses (Section 7 and Appendix D).

Reads tables/instrument/*.csv (written by analyze_instrument.py), the final LLM analysis tables
and tables/cost_and_prior/dpt_pool_terminal.csv (written by analyze_cost_and_prior.py), and writes
figures/fig_instrument.pdf and figures/fig_instrument_app.pdf.

    python analysis/make_figures_instrument.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from figure_style import ENV_LABEL, apply_style, outside_legend, panel_title, sentence_case
from finetuned_pool import analysis_tables

REPO = Path(__file__).resolve().parents[1]
INS = REPO / "tables/instrument"
LLM = analysis_tables(REPO / "runs", "zoo", "e2_eval", "heldout")
DPT = REPO / "runs/dpt_summary"
REV = REPO / "tables/cost_and_prior"
OUT = REPO / "figures"

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8a6fd1"
MAG = "#b0256f"
ENV_COL = {"faultloc": "#b0256f", "clinic": "#2f4b7c", "text_bandit": "#8d8a84", "clinic_heldout": "#6f8fb8"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
POOL_MARK = {"e2": "o", "zoo": "s", "olmo3_stages": "^", "olmo2_stages": "v"}
METHOD_STYLE = {  # name: (label, colour, linestyle)
    "uniform online": ("uniform online", INK2, "-"),
    "successive halving": ("successive halving", BLUE, "-"),
    "LUCB": ("LUCB", VIOLET, "-"),
    "S1 screen (top half) + halving": ("offline screen + halving", ORANGE, "-"),
    "S1 screen (top quarter) + uniform": ("offline screen + uniform", ORANGE, ":"),
}

apply_style()


def kappa_excess() -> pd.DataFrame:
    cov = pd.concat([pd.read_csv(f) for f in LLM.glob("c1_covariance__*.csv")], ignore_index=True)
    cov["label"] = cov["pool"] + "/" + cov["env"] + np.where(cov["pool"] == "e2", "/s" + cov["group"].astype(str), "")
    a6 = pd.read_csv(INS / "a6_frequency.csv")
    return cov.merge(a6[["label", "obs_test_q50"]], on="label")


def dpt_points() -> pd.DataFrame:
    """Pool-level kappa from seed-averaged candidate scores (online terminal loss after the full budget, written by
    analyze_cost_and_prior.py), and the preregistered H1 effect at q = 0.5."""
    c = pd.read_csv(REV / "dpt_pool_terminal.csv")
    h = pd.read_csv(DPT / "h1_selection_effect__terminal_loss.csv")
    rows = []
    for fam, g in c.groupby("family"):
        U, L = g.offline.to_numpy(), g.online.to_numpy()
        kappa = 1 - np.cov(U, L, ddof=0)[0, 1] / np.var(U)
        eff = h[(h.family == fam) & (h.split == "test_q50") & (h.method.str.contains("pool"))]["mean"]
        rows.append({"family": fam, "kappa": kappa, "excess": float(eff.iloc[0]) if len(eff) else np.nan})
    return pd.DataFrame(rows)


def kappa_panel(ax, letter):
    """Pool diagnostic kappa against the observed excess, for the LLM groups and the two DPT pools."""
    ke = kappa_excess()
    xlim = (-3.8, 2.2)    # 2026-11-18: wide enough for every LLM group at its true kappa (min -3.4); was -1.5 with clipping
    ax.axvspan(1, xlim[1], color="#b33a3a", alpha=0.08, lw=0, zorder=0)
    ax.axhspan(-0.085, 0.10, color="#eceae4", alpha=0.45, lw=0, zorder=0)
    ax.grid(True, color=GRID, linewidth=0.4, zorder=1)
    ax.axvline(1, color=INK2, lw=0.65, ls="--", zorder=2)
    ax.axhline(0.10, color=INK2, lw=0.65, ls=":", zorder=2)
    ax.text(xlim[1] - 0.06, -0.07, "$\\kappa > 1$\ndanger zone", fontsize=6.0, color="#b33a3a",
            fontweight="bold", ha="right", va="bottom", multialignment="right")      # empty lower right, clear of the faultloc points
    assert ke.kappa.between(*xlim).all(), ke.kappa.describe()
    for r in ke.itertuples():
        ax.scatter(r.kappa, r.obs_test_q50, s=18, marker=POOL_MARK[r.pool], color=ENV_COL[r.env],
                   edgecolors="white", linewidths=0.4, zorder=3)
    for r in dpt_points().itertuples():
        off_scale = not (xlim[0] <= r.kappa <= xlim[1])
        x = xlim[0] + 0.08 if off_scale else r.kappa
        # an off-scale point is drawn as a left-pointing marker on the axis edge, its value written beside it
        ax.scatter(x, r.excess, s=30 if off_scale else 36, marker="<" if off_scale else "*",
                   color=ORANGE if r.family == "darkroom" else BLUE, edgecolors="white", linewidths=0.3,
                   zorder=4, clip_on=False)
        if r.family == "darkroom":
            ax.annotate("Dark Room DPT (+0.51)", (x, r.excess), fontsize=5.8,
                        xytext=(-6, -1), textcoords="offset points", ha="right", va="center",
                        color=INK, fontweight="bold")
        else:
            ax.annotate(f"DPT bandit, $\\kappa = {r.kappa:.0f}$ (off scale)", (x, r.excess), fontsize=5.8,
                        xytext=(4, -5), textcoords="offset points", ha="left", va="top", color=INK2)
    # Annotate fine-tuned faultloc cluster (3/3 flagged) and text_bandit s1 false negative
    fl_ke = ke[ke.label.str.startswith("e2/faultloc")]
    ax.text(0.94, 0.37, f"FT faultloc ({int((fl_ke.kappa > 1).sum())}/{len(fl_ke)})", fontsize=5.6, color=MAG,
            fontweight="bold", ha="right", va="center")     # left of the kappa = 1 line, above the cluster
    tb_s1 = ke[ke.label == "e2/text_bandit/s1"].iloc[0]
    ax.annotate("text bandit, seed 1 (0.22)", (tb_s1.kappa, tb_s1.obs_test_q50),
                xytext=(-7, 3), textcoords="offset points", fontsize=5.5, color=INK2, ha="right", va="bottom",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.45, shrinkA=0, shrinkB=3))
    ax.set_xlim(*xlim)
    ax.set_xticks([-3, -2, -1, 0, 1, 2])
    ax.set_ylim(-0.085, 0.56)
    ax.set_xlabel(r"$\kappa = -\mathrm{Cov}(U,D)/\mathrm{Var}(U)$")
    ax.set_ylabel("online gap, $q = 0.5$")
    panel_title(ax, letter, "Pool diagnostic and selection loss")


def main_figure():
    rv = pd.read_csv(INS / "a1_reliability_validity.csv")
    ad = pd.read_csv(INS / "a4_adaptive.csv")
    so = pd.read_csv(LLM / "selection_outcomes.csv")
    so = so[so.split == "test_q50"]
    so["label"] = so["pool"] + "/" + so["env"] + np.where(so["pool"] == "e2", "/s" + so["group"].astype(str), "")
    cost = pd.read_csv(LLM / "cost_by_part.csv")
    cost = cost[cost.pool.isin(["e2", "zoo"])].groupby("part").seconds.sum()
    c_s4 = cost["S4"] / cost["oracle"]

    # 2026-11-18 presentation pass: one legend over (a) and one over (b, c) instead of 13 shared keys, so each
    # key sits above the panel it explains and no "(a)" / "(b, c)" suffixes are needed.
    fig = plt.figure(figsize=(6.9, 2.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.045, h_pad=0.03, wspace=0.02)
    left, right = fig.subfigures(1, 2, width_ratios=[1, 2.05], wspace=0.0)
    axes = [left.subplots()] + list(right.subplots(1, 2))

    environment_key = [Line2D([], [], marker="o", ls="", color=ENV_COL[env],
                              ms=4, label=ENV_LABEL[env]) for env in ENV_COL]
    pool_key = [Line2D([], [], marker=marker, ls="", color=INK2, ms=4, label=label)
                for marker, label in (("o", "fine-tuned"), ("s", "open models"))]
    measure_key = [Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="offline score"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="online score")]
    procedure_key = [Line2D([], [], color=color, ls=style, lw=1.2, marker="o", ms=2.2,
                            label=label) for label, color, style in METHOD_STYLE.values()]
    baseline_key = [Line2D([], [], marker="s", ls="", color=color, ms=4, label=label)
                    for color, label in ((ORANGE, "offline test"), (AQUA, "online pilot"),
                                         (INK, "full online validation"))]
    for sub, keys, ncol in ((left, environment_key + pool_key + measure_key, 3),
                            (right, procedure_key + baseline_key, 3)):
        leg = outside_legend(sub, keys, ncol=ncol, columnspacing=0.6, handletextpad=0.25)
        for t in leg.get_texts():
            t.set_fontsize(7.2)

    # (a) reliability vs validity of the offline test, groups with >= 12 candidates
    ax = axes[0]
    ax.axhspan(-1, 0, color=ORANGE, alpha=0.07, lw=0, zorder=0)
    ax.grid(True, color=GRID, linewidth=0.4, zorder=1)
    ax.axhline(0, color=INK2, lw=0.65, ls="--", zorder=2)
    for ins, filled in (("offline curve (S1)", True), ("online, all tasks", False)):
        s = rv[(rv.instrument == ins) & (rv.n_candidates >= 12)]
        for r in s.itertuples():
            col = ENV_COL[r.env]
            ax.scatter(r.reliability_sb, r.validity_tau, s=18 if filled else 15, marker=POOL_MARK[r.pool],
                       facecolors=col if filled else "white", edgecolors=col, linewidths=0.75, zorder=3)
    fl = rv[(rv.instrument == "offline curve (S1)") & rv.label.str.startswith("e2/faultloc")]
    ax.set_xlim(0.8, 1.005)
    ax.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0])
    ax.set_ylim(-0.45, 1.05)
    ax.set_xlabel("reliability (split-half)")
    ax.set_ylabel(r"validity ($\tau$ with online test)")
    ax.text(0.805, -0.43, "negative rank agreement", fontsize=6.0, color="#b33a3a", va="bottom", style="italic")
    left = fl.loc[fl.reliability_sb.idxmin()]           # leader line to a real point (the leftmost faultloc group)
    ax.annotate("faultloc, offline\n(reliable, invalid)",
                (left.reliability_sb, left.validity_tau),
                xytext=(0.875, -0.16), textcoords="data",
                fontsize=5.6, ha="center", va="center", color=MAG, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=MAG, alpha=0.9, linewidth=0.45),
                arrowprops=dict(arrowstyle="-", color=MAG, lw=0.45, shrinkA=0, shrinkB=3))
    panel_title(ax, "a", "Reliability and validity")

    # (b, c) cost vs regret
    n_fl = ad.loc[ad.label.str.startswith("e2/faultloc"), "label"].nunique()
    n_other = ad.loc[~ad.label.str.startswith("e2/faultloc"), "label"].nunique()
    for ax, letter, fam, title in ((axes[1], "b", True, f"Fine-tuned faultloc ({n_fl} groups)"),
                                   (axes[2], "c", False, f"Other pools ({n_other} groups)")):
        ax.grid(True, color=GRID, linewidth=0.4, zorder=1)
        sel = ad.label.str.startswith("e2/faultloc") == fam
        sub = ad[sel]
        for m, (lab, col, ls) in METHOD_STYLE.items():
            g = sub[sub.method == m].groupby("budget")[["cost", "regret"]].mean().sort_index()
            sem = sub[sub.method == m].groupby("budget")["regret"].sem().reindex(g.index)
            ax.plot(g.cost, g.regret, color=col, ls=ls, lw=1.15, marker="o", ms=2.3, label=lab, zorder=3)
            if m in ("successive halving", "S1 screen (top half) + halving"):
                ax.fill_between(g.cost, np.maximum(0, g.regret - sem), g.regret + sem,
                                color=col, alpha=0.12, linewidth=0, zorder=2)
        s_off = sub[sub.method == "offline only (S1)"].regret.mean()
        s4 = so[(so.selector == "S4_online_pilot") & (so.label.str.startswith("e2/faultloc") == fam)].selection_regret.mean()
        orc = so[(so.selector == "oracle_online") & (so.label.str.startswith("e2/faultloc") == fam)].selection_regret.mean()
        c_s1 = sub[sub.method == "offline only (S1)"].cost.mean()
        ax.scatter([c_s1], [s_off], marker="s", s=24, color=ORANGE, edgecolors="white", linewidths=0.4, zorder=5)
        if fam:
            ax.annotate(f"offline test ({s_off:.2f})", (c_s1, s_off), fontsize=6.0, fontweight="bold",
                        xytext=(6, -12), textcoords="offset points", color=ORANGE, ha="left", va="top",
                        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5, shrinkA=0, shrinkB=3))
        else:
            ax.annotate(f"offline test ({s_off:.2f})", (c_s1, s_off), fontsize=6.0, fontweight="bold",
                        xytext=(6, 6), textcoords="offset points", color=ORANGE, ha="left", va="bottom",
                        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5, shrinkA=0, shrinkB=3))
        ax.scatter([c_s4], [s4], marker="s", s=24, color=AQUA, edgecolors="white", linewidths=0.4, zorder=5)
        if fam:
            ax.annotate("online pilot (0.00)", (c_s4, s4), fontsize=5.8, fontweight="bold",
                        xytext=(16, 4), textcoords="offset points", color="#11855c", ha="left", va="bottom",
                        arrowprops=dict(arrowstyle="-", color=AQUA, lw=0.5, shrinkA=0, shrinkB=3))
        else:
            ax.annotate("online pilot", (c_s4, s4), fontsize=6.0, fontweight="bold",
                        xytext=(9, 0), textcoords="offset points", color="#11855c", ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=AQUA, lw=0.5, shrinkA=0, shrinkB=3))
        ax.scatter([1.0], [orc], marker="s", s=20, color=INK, zorder=5)
        ax.set_xlabel(r"cost ($\times$ full online)")
        ax.set_xlim(-0.03, 1.65)
        if fam:
            ax.set_ylim(-0.01, 0.36)
        else:
            ax.set_ylim(-0.002, 0.058)
            ax.text(0.98, 0.97, "y-axis about 6$\\times$ finer than (b)", transform=ax.transAxes, ha="right",
                    va="top", fontsize=6.0, color=INK2, style="italic")
        # Highlight the 10% successive halving budget
        sh = sub[(sub.method == "successive halving") & (sub.budget == 0.1)][["cost", "regret"]].mean()
        ax.scatter([sh.cost], [sh.regret], s=36, facecolors="none", edgecolors=BLUE, linewidths=0.9, zorder=6)
        if fam:
            off_r = sub[sub.method == "offline only (S1)"].regret.mean()
            ax.annotate(f"10% halving: {sh.regret:.2f}\n({off_r / sh.regret:.0f}× lower regret)", (sh.cost, sh.regret), fontsize=5.6,
                        xytext=(14, 20), textcoords="offset points", color=BLUE, fontweight="bold",
                        ha="left", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=BLUE, alpha=0.9, linewidth=0.45),
                        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.55, shrinkA=0, shrinkB=3))
        else:
            ax.annotate(f"10%: {sh.regret:.2f}", (sh.cost, sh.regret), fontsize=6.0,
                        xytext=(0.13, 0.021), textcoords="data", color=BLUE, fontweight="bold",   # between curves
                        ha="left", va="bottom",
                        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5, shrinkA=0, shrinkB=3))
        ax.set_ylabel("test regret, $q = 0.5$")
        panel_title(ax, letter, title)
    sentence_case(fig).savefig(OUT / "fig_instrument.pdf")
    plt.close(fig)


def appendix_figure():
    a3 = pd.read_csv(INS / "a3_sensitivity.csv", index_col=0)
    gate = pd.read_csv(INS / "a5_gate.csv")
    p2 = pd.read_csv(INS / "a2_power.csv")
    fig = plt.figure(figsize=(6.9, 4.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03, wspace=0.06, hspace=0.06)
    # 2026-11-18: one row subfigure per pair of panels, so each legend sits above the panel it explains
    # (b's keys over b, c's over c, d's over d) while the two panels of a row stay aligned
    top, bottom = fig.subfigures(2, 1, hspace=0.04)
    axes = list(top.subplots(1, 2)) + list(bottom.subplots(1, 2))

    ax = axes[0]
    order = ["offline, shortest", "offline, middle", "offline, full length", "offline curve (S1)", "full-info QA (S3)",
             "demo NLL (S2)", "own-action drop (S5)", "explore after trap (S5)", "belief entropy (S5)",
             "online pilot (S4)", "online, all tasks"]
    cols = ["e2 faultloc_tau", "e2 other_tau", "zoo+stages_tau"]
    M = a3.reindex(order)[cols].to_numpy()
    # softened RdBu (2026-11-18): the outer 18% of each end is dropped so every value reads in black text
    soft = mpl_colors.LinearSegmentedColormap.from_list("RdBu_soft", plt.get_cmap("RdBu")(np.linspace(0.18, 0.82, 256)))
    mesh = ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, M, cmap=soft,
                         vmin=-1, vmax=1, shading="flat", edgecolors="white", linewidth=0.8, rasterized=False)
    for sep_y in (3.5, 5.5, 8.5):
        ax.axhline(sep_y, color=INK, linewidth=0.75, zorder=4)
    ax.set_xlim(-0.5, M.shape[1] - 0.5)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            # true minus sign; text colour from the cell's own luminance (2026-11-18), not a |tau| cut-off
            lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                   for c in mesh.cmap(mesh.norm(M[i, j]))[:3]]
            lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]        # WCAG relative luminance
            dark = 1.05 / (lum + 0.05) > (lum + 0.05) / 0.05                  # white contrasts more than black
            ax.text(j, i, f"{M[i, j]:+.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6,
                    fontweight="bold" if i in (3, 9, 10) else "normal",
                    color="white" if dark else INK)
    ax.set_yticks(range(len(order)), [o.split(" (S")[0] for o in order], fontsize=6)   # no S1-S5 codes (2026-11-18)
    ax.set_xticks(range(3), ["fine-tuned\nfaultloc", "fine-tuned clinic,\ntext bandit", "open models\nand stages"], fontsize=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    panel_title(ax, "a", "Instrument validity")
    colour_bar = top.colorbar(mesh, ax=ax, orientation="vertical", shrink=0.8, fraction=0.05, pad=0.02,
                              ticks=[-1, 0, 1])
    colour_bar.set_label(r"Kendall $\tau$", fontsize=6.5, labelpad=1)
    colour_bar.ax.tick_params(labelsize=6, length=2, pad=1)
    colour_bar.solids.set_rasterized(False)

    kappa_panel(axes[1], "b")

    ax = axes[2]
    ax.axvspan(75, 165, color="#f8e8ef", alpha=0.45, lw=0, zorder=0)
    ax.grid(True, color=GRID, linewidth=0.4, zorder=1)
    g = gate[gate.scope == "all candidates"]
    for lab, sub in g.groupby("label"):
        pos = bool(sub.flag_full.iloc[0])
        col = ENV_COL["faultloc"] if pos else "#b8b6b0"
        sub = sub.sort_values("n_tasks")
        ax.plot(sub.n_tasks, sub.p_flag, color=col, lw=1.25 if pos else 0.7,
                marker="o", ms=2.4 if pos else 1.6, zorder=3 if pos else 2)
    ax.set_xscale("log")
    ax.set_xlim(4.5, 165)
    ax.set_xticks([5, 10, 20, 40, 75, 150], ["5", "10", "20", "40", "75", "150"])
    ax.set_xlabel("online tasks per candidate")
    ax.set_ylabel(r"P($\hat\kappa > 1$)")
    panel_title(ax, "c", "Covariance gate")

    ax = axes[3]
    ax.axhspan(0, 0.10, color="#eceae4", alpha=0.5, lw=0, zorder=0)
    ax.grid(True, color=GRID, linewidth=0.4, zorder=1)
    for env in ("faultloc", "clinic", "text_bandit"):
        s = p2[(p2.env == env) & (p2.n_tasks == 150)].sort_values("n_seeds")
        ax.plot(s.n_seeds, s.mde_80, color=ENV_COL[env], marker="o", ms=2.6, lw=1.2, label=ENV_LABEL[env], zorder=3)
    ax.axhline(0.10, color=INK2, lw=0.65, ls=":", zorder=2)
    ax.set_xlim(2.6, 10.4)
    ax.set_xticks([3, 4, 5, 6, 8, 10])
    ax.set_xlabel("seeds (150 test tasks)")
    ax.set_ylabel("minimum detectable gap")
    ax.set_ylim(0, 0.6)
    panel_title(ax, "d", "Power of the design")
    env_key = [Line2D([], [], marker="o", ls="", color=ENV_COL[env], ms=4, label=ENV_LABEL[env]) for env in ENV_COL]
    keys_b = env_key + [Line2D([], [], marker=marker, ls="", color=INK2, ms=4, label=label)
                        for marker, label in (("o", "fine-tuned"), ("s", "open models"), ("^", "OLMo 3 stages"),
                                              ("v", "OLMo 2 stages"), ("*", "DPT pool"))]
    keys_b += [Line2D([], [], color=INK2, ls=":", lw=0.65, label="0.10 threshold")]
    keys_c = [Line2D([], [], color=ENV_COL["faultloc"], lw=1.2, label=r"$\kappa > 1$ groups"),
              Line2D([], [], color="#b8b6b0", lw=0.8, label=r"$\kappa \leq 1$ groups")]
    keys_d = env_key[:3] + [Line2D([], [], color=INK2, ls=":", lw=0.65, label="0.10 threshold")]
    leg_kw = dict(frameon=False, fontsize=7.2, handletextpad=0.3, columnspacing=0.7, labelspacing=0.25,
                  borderaxespad=0.2)
    top.legend(handles=keys_b, loc="outside upper right", ncol=4, **leg_kw)
    bottom.legend(handles=keys_c, loc="outside upper left", ncol=2, **leg_kw)
    bottom.legend(handles=keys_d, loc="outside upper right", ncol=4, **leg_kw)
    sentence_case(fig).savefig(OUT / "fig_instrument_app.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main_figure()
    appendix_figure()
    print("wrote", OUT / "fig_instrument.pdf", OUT / "fig_instrument_app.pdf")
