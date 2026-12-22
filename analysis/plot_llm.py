"""Plot fine-tuned and open-model losses, the task-frequency sweep and the Bayes swap."""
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
from figure_style import apply_style, outside_legend, panel_title, sentence_case
from e2_sources import analysis_tables, e2_candidate_dirs

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "runs"
TAB = analysis_tables(ROOT, "e2_eval", "zoo")
ORG = REPO / "runs/dpt_summary"
OUT = REPO / "figures"

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8a6fd1"
ENV_COL = {"faultloc": "#b0256f", "clinic": "#2f4b7c", "text_bandit": "#8d8a84"}
MAG, NAVY, AQUA_TXT = "#b0256f", "#1f3f73", "#11855c"
MISUSE, MISSING = MAG, ORANGE          # same meaning as in Figure 1: misread (magenta), never looks (orange)
BAYES_PAIR = "#c9c7c2"                  # grey base, as the L_oo segment of the methods figure
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
RECIPES = [("sft_answer_only", "answer-only SFT", ORANGE), ("sft_infogain", "info-gain SFT", AQUA),
           ("sft_greedy", "greedy SFT", BLUE), ("grpo_outcome", "outcome GRPO", VIOLET)]
COLOR = {r: c for r, _, c in RECIPES}
SIZE = {0.25: 9, 0.5: 16, 1.0: 26}
ENVS = [("faultloc", "faultloc"), ("clinic", "clinic"), ("text_bandit", "text bandit")]

apply_style()


def validation_scores() -> pd.DataFrame:
    rows = []
    for d in e2_candidate_dirs(ROOT):
        recipe, rest = d.name.split("__")
        seed, ckpt = rest.split("-c")
        m = {}
        for line in (d / "metrics.jsonl").read_text().splitlines():
            m.update(json.loads(line))
        for env, _ in ENVS:
            rows.append(dict(recipe=recipe, seed=int(seed[1:]), ckpt=float(ckpt), env=env,
                             off=m[f"{env}/valid/offline_curve"], on=m[f"{env}/valid/online"]))
    return pd.DataFrame(rows)


df = validation_scores()
assert len(df) == 36 * df.seed.nunique(), len(df)   # 12 checkpoints x 3 envs per seed
h1 = pd.read_csv(TAB / "h1_offline_vs_online_pick__e2.csv")
dec = pd.read_csv(TAB / "e3_decomposition.csv")
sel = pd.read_csv(TAB / "selection_outcomes.csv")

# (a)-(c) supplied-history vs self-collected validation loss, every candidate of every seed
COV = pd.read_csv(TAB / "c1_covariance__e2.csv")


def badge(env: str) -> str:
    """Covariance sign over seeds and the mean H1 excess at q = 0.5, from the analysis tables."""
    c = COV[COV.env == env]
    neg, n = int((c.cov_UD < 0).sum()), len(c)
    ex = h1[(h1.env == env) & (h1.split == "test_q50")]["mean"].item()
    if neg == n:
        sign = f"$\\mathrm{{Cov}}(U,D) < 0$ ($\\kappa = {c.kappa.min():.1f}$–${c.kappa.max():.1f}$)"
    elif neg == 0:
        sign = "$\\mathrm{Cov}(U,D) > 0$"
    else:
        sign = f"$\\mathrm{{Cov}}(U,D) > 0$ in {n - neg}/{n} seeds"
    return f"{sign}, online gap ${ex:+.2f}$"


BADGE_INFO = {
    "faultloc": (badge("faultloc"), MAG, (0.97, 0.94), "right", "top"),
    "clinic": (badge("clinic"), INK2, (0.03, 0.94), "left", "top"),
    "text_bandit": (badge("text_bandit"), INK2, (0.03, 0.94), "left", "top"),
}
def pool_panel(ax, env: str, title: str, tag: str) -> None:
    """Offline against online validation loss for every fine-tuned candidate of every seed."""
    g = df[df.env == env]
    # Linear OLS trend across the 36 candidates to visualize sign of Cov(U, D)
    slope, intercept = np.polyfit(g.off, g.on, 1)
    x_line = np.linspace(g.off.min(), g.off.max(), 50)
    ax.plot(x_line, slope * x_line + intercept, color=MAG if slope < 0 else INK2,
            linestyle=(0, (3, 2)), linewidth=0.85, alpha=0.6, zorder=2)
    for recipe, _, col in RECIPES:
        r = g[g.recipe == recipe]
        ax.scatter(r.off, r.on, s=r.ckpt.map(SIZE), color=col, alpha=0.85, linewidths=0.3,
                   edgecolors="white", zorder=3)
    for s, gs_ in g.groupby("seed"):
        o = gs_.loc[gs_.off.idxmin()]
        n = gs_.loc[gs_.on.idxmin()]
        ax.scatter([o.off], [o.on], s=36, facecolors="none", edgecolors=INK, linewidths=0.8, zorder=4)
        ax.scatter([n.off], [n.on], s=42, marker="s", facecolors="none", edgecolors=INK, linewidths=0.8, zorder=4)
    btxt, bcol, bpos, bha, bva = BADGE_INFO[env]
    ax.text(bpos[0], bpos[1], btxt, transform=ax.transAxes, ha=bha, va=bva, fontsize=5.8,
            color=INK, fontweight="bold" if env == "faultloc" else "normal",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=bcol, alpha=0.92, linewidth=0.45),
            zorder=5)
    panel_title(ax, tag, f"Fine-tuned {title}")
    ax.grid(True, color=GRID, linewidth=0.4)
    ax.margins(x=0.08, y=0.18)
    ax.set_xlabel("offline loss")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_ylabel("online loss")




# (b) zoo of 15 open models on faultloc: positive covariance, offline selection is safe. Every model is shown:
# marker = family (legend), size = parameters, and the size is written beside each point.
def zoo_panel(z_ax, fs=5.8, badge="$\\mathrm{Cov}(U,D) > 0$ ($\\tau = 0.68$), online gap $+0.02$", only_picks=False):
    z = pd.read_csv(REPO / "tables/zoo_models.csv")
    z = z[(z.pool == "zoo") & (z.env == "faultloc")]
    FAMILY = [("Qwen3", "o", BLUE), ("Gemma 3", "s", AQUA), ("Llama 3", "^", ORANGE),
              ("Phi-4", "D", VIOLET), ("OLMo 3 7B", "v", MAG)]
    # label text and offset (points) per model, placed by hand to avoid overlaps
    ZLAB = {
        "Gemma 3 12B": ("Gemma 3 12B", (-2, 8), "left", "bottom"),
        "Phi-4 14B": ("Phi-4 14B", (7, 0), "left", "center"),
        "Qwen3 8B": ("8B", (-5, 2), "right", "center"),
        "Qwen3 4B": ("4B", (-6, 0), "right", "center"),
        "Gemma 3 4B": ("4B", (-5, 1), "right", "center"),
        "Phi-4-mini 3.8B": ("mini 3.8B", (3, -15), "center", "top"),
        "OLMo 3 7B Instruct": ("Instruct", (-9, 8), "right", "bottom"),
        "Qwen3 1.7B": ("1.7B", (-3, 6), "right", "bottom"),
        "OLMo 3 7B DPO": ("DPO", (11, -7), "left", "top"),
        "Qwen3 14B": ("14B", (-2, -9), "center", "top"),
        "Llama 3.1 8B": ("8B", (-2, 8), "center", "bottom"),
        "OLMo 3 7B SFT": ("SFT", (7, -4), "left", "top"),
        "Llama 3.2 3B": ("3B", (6, -5), "left", "top"),
        "Qwen3 0.6B": ("0.6B", (-5, 4), "right", "bottom"),
        "Gemma 3 1B": ("1B", (5, -3), "left", "top"),
    }
    z_slope, z_int = np.polyfit(z.offline, z.online_valid, 1)
    zx_line = np.linspace(z.offline.min(), z.offline.max(), 50)
    z_ax.plot(zx_line, z_slope * zx_line + z_int, color=INK2, linestyle=(0, (3, 2)),
              linewidth=0.85, alpha=0.55, zorder=2)
    for fam, mk, fcol in FAMILY:
        r = z[z.label.str.startswith(fam.split(" 7B")[0])]
        z_ax.scatter(r.offline, r.online_valid, s=8 + 2.8 * r["size"], marker=mk, color=fcol, alpha=0.88,
                     linewidths=0.35, edgecolors="white", zorder=3, label=fam)
    for row in z.itertuples():
        if only_picks and row.label not in ("Gemma 3 12B", "Phi-4 14B"):
            continue                    # column figure: marker size already encodes parameters
        text, off, ha, va = ZLAB[row.label]
        pick = row.label in ("Gemma 3 12B", "Phi-4 14B")
        arrow = dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=2) if row.label in ("OLMo 3 7B Instruct", "Phi-4-mini 3.8B", "OLMo 3 7B DPO") else None
        z_ax.annotate(text, (row.offline, row.online_valid), xytext=off, textcoords="offset points", ha=ha,
                      va=va, fontsize=fs if not pick else fs + 0.3, color=INK if pick else INK2,
                      fontweight="bold" if pick else "normal", arrowprops=arrow)
    o, n = z.loc[z.offline.idxmin()], z.loc[z.online_valid.idxmin()]
    z_ax.scatter([o.offline], [o.online_valid], s=60, facecolors="none", edgecolors=INK, linewidths=0.8, zorder=4)
    z_ax.scatter([n.offline], [n.online_valid], s=55, marker="s", facecolors="none", edgecolors=INK, linewidths=0.8,
                 zorder=4)
    z_ax.text(0.03, 0.94, badge,
              transform=z_ax.transAxes, ha="left", va="top", fontsize=fs, color=INK, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=AQUA, alpha=0.92, linewidth=0.45),
              zorder=5)
    family_key = [Line2D([], [], marker=marker, ls="", color=fcol, ms=4.5, label=family)
                  for family, marker, fcol in FAMILY]
    panel_title(z_ax, "b", "Open-model pool (faultloc)")
    z_ax.grid(True, color=GRID, linewidth=0.4)
    z_ax.set_xlabel("offline loss")
    z_ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    z_ax.set_xlim(0.35, 0.89)
    z_ax.set_ylim(0.14, 0.96)
    return FAMILY, family_key




recipe_key = [Line2D([], [], marker="o", ls="", color=col, ms=4, label=lab)
              for _, lab, col in RECIPES]
checkpoint_key = [Line2D([], [], marker="o", ls="", color=INK2, ms=np.sqrt(size),
                        label=f"{int(checkpoint * 100)}% checkpoint") for checkpoint, size in SIZE.items()]
pick_key = [Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=6, label="offline pick"),
            Line2D([], [], marker="s", ls="", mfc="none", mec=INK, ms=6, label="online pick")]
# Main-text column figure (fig_e2_ft.pdf, 2026-11-18 review): fine-tuned faultloc pool alone, larger type.
with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}):
    fig_ft = plt.figure(figsize=(3.35, 3.95), layout="constrained")
    ax_ft, ax_zoo = fig_ft.subplots(2, 1, height_ratios=[1, 1.05])
    pool_panel(ax_ft, "faultloc", "faultloc", "a")
    panel_title(ax_ft, "a", "Fine-tuned Qwen3-1.7B, 72 candidates")
    ax_ft.title.set_fontsize(8)
    for t in ax_ft.texts:
        t.set_fontsize(7.2)
        t.set_text("Negative association in every seed, online gap $+0.24$")
    ax_ft.set_ylim(0.12, 0.69)          # headroom so the badge sits above the GRPO points at top right
    _, family_key = zoo_panel(ax_zoo, fs=7.2, badge="Positive association, online gap $+0.02$", only_picks=True)
    panel_title(ax_zoo, "b", "15 open models")
    ax_zoo.title.set_fontsize(8)
    ax_zoo.set_ylabel("online loss")
    fig_ft.legend(handles=family_key, loc="outside lower center", fontsize=7.5, frameon=False, ncol=5,
                  handletextpad=0.15, columnspacing=0.5, borderaxespad=0.1)
    ft_key = recipe_key + pick_key
    fig_ft.legend(handles=ft_key, loc="outside upper center", ncol=3, frameon=False, fontsize=7.5,
                  handletextpad=0.25, columnspacing=0.6, labelspacing=0.25, borderaxespad=0.2)
    sentence_case(fig_ft).savefig(OUT / "fig_e2_ft.pdf")
    plt.close(fig_ft)

# Appendix figure (fig_e2_app.pdf): 1x2 panels: fine-tuned clinic and text_bandit, encoded as Figure 4a.
fig_app = plt.figure(figsize=(6.9, 2.2), layout="constrained")
fig_app.get_layout_engine().set(w_pad=0.05, h_pad=0.03, wspace=0.06, hspace=0.05)
app_axes = fig_app.subplots(1, 2)
for ax, (env, title), tag in zip(app_axes, ENVS[1:], "ab"):
    pool_panel(ax, env, title, tag)
blank = Line2D([], [], ls="", label=" ")
key_rows = [recipe_key + pick_key[:1], checkpoint_key + [blank] + pick_key[1:]]   # pick keys share column 5
outside_legend(fig_app, [key_rows[row][column] for column in range(5) for row in range(2)], ncol=5)
sentence_case(fig_app).savefig(OUT / "fig_e2_app.pdf")

# Figure 5 (fig_e2_swap.pdf): 1x2 panels: (a) shift and (b) exact-Bayes swap of the faultloc picks at two
# reference priors (2026-11-18 review: larger type, and the misread/missing split shown under both priors).
# Panel (b) reads tables/logger_sweep_e2ext/swap_qtrain_per_pick.csv (analyze_logger_sweep.py).
s50 = sel[(sel.split == "test_q50") & (sel.pool == "e2")]
SWAP = REPO / "tables/logger_sweep_e2ext/swap_qtrain_per_pick.csv"
BIG = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
       "legend.fontsize": 8.5}
with plt.rc_context(BIG):
    fig2 = plt.figure(figsize=(6.9, 2.2), layout="constrained")
    fig2.get_layout_engine().set(w_pad=0.05, h_pad=0.03, wspace=0.08, hspace=0.04)
    b, c = fig2.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.0]})

    # (a) excess online loss of the offline pick against the test shift, with Dark Room for reference
    qs = [0.05, 0.5, 0.95]
    splits = ["test_q05", "test_q50", "test_q95"]
    dr = pd.read_csv(ORG / "h1_selection_effect__terminal_loss.csv")
    dr = dr[(dr.family == "darkroom") & (dr.method == "dpt_pool")].set_index("split").loc[splits]
    b.plot(qs, dr["mean"], color=INK2, linestyle=(0, (3, 2)), linewidth=1.2, marker="o", markersize=3.4, zorder=2)
    b.text(0.99, dr["mean"].iloc[-1], "Dark Room DPT", ha="left", va="center", fontsize=8.5, fontweight="bold",
           color=INK2)
    for env, title in ENVS:
        col = ENV_COL[env]
        r = h1[h1.env == env].set_index("split").loc[splits]
        b.plot(qs, r["mean"], color=col, marker="o", markersize=4.2, linewidth=1.7, zorder=4)
        b.fill_between(qs, r["boot_lo"], r["boot_hi"], color=col, alpha=0.16, linewidth=0, zorder=2)
        dy = {"text_bandit": 0.055, "clinic": -0.06}.get(env, 0.0)
        b.text(0.99, r["mean"].iloc[-1] + dy, title, ha="left", va="center", fontsize=8.5, fontweight="bold", color=col)
    b.axhline(0.10, color=INK2, linewidth=0.7, linestyle=(0, (1, 2)), zorder=2)
    b.text(0.99, 0.128, "0.10 threshold", fontsize=7.5, color=INK2, va="center", ha="left", style="italic")
    b.set_xticks(qs, ["0.05 (train)", "0.5", "0.95"])
    b.set_xlim(-0.02, 1.30)
    b.spines["bottom"].set_bounds(-0.02, 1.0)
    b.set_xlabel("rare-task share at test")
    b.set_ylabel("online loss gap")
    b.grid(True, color=GRID, linewidth=0.4)
    panel_title(b, "a", "Online gap grows with the rare-task share")
    b.title.set_fontsize(9)

    # (b) faultloc picks: misread and missing evidence at the deployment and the training reference prior
    sw = pd.read_csv(SWAP)
    sw = sw[sw.env == "faultloc"]
    groups = [("offline", "deploy", "offline pick\n$q = 0.5$ ref."), ("offline", "train", "offline pick\n$q = 0.05$ ref."),
              ("online", "deploy", "online pick\n$q = 0.5$ ref."), ("online", "train", "online pick\n$q = 0.05$ ref.")]
    x = np.array([0.0, 1.25, 2.85, 4.1])
    for xi, (role, prior, _) in zip(x, groups):
        g = sw[sw.role == role]
        mis, miss = g[f"misread_{prior}"].to_numpy(), g[f"missing_{prior}"].to_numpy()
        base = g[f"L_oo_{prior}"].to_numpy()
        # 2026-11-18 bar audit: the axis is online loss, so the stack starts from the Bayes pair's loss L_oo and
        # its top is the pick's online loss L_mm = L_oo + misread + missing (same height under both priors).
        tot = base + mis + miss
        assert np.allclose(tot, g.L_mm.to_numpy(), atol=1e-9), (role, prior)
        c.bar(xi, base.mean(), 0.62, color=BAYES_PAIR, edgecolor="white", linewidth=0.4, zorder=3)
        c.bar(xi, mis.mean(), 0.62, bottom=base.mean(), color=MISUSE, edgecolor="white", linewidth=0.4, zorder=3)
        c.bar(xi, miss.mean(), 0.62, bottom=base.mean() + mis.mean(), color=MISSING, edgecolor="white",
              linewidth=0.4, zorder=3)
        jit = np.linspace(-0.07, 0.07, len(tot))
        c.scatter(xi + 0.47 + jit, tot, s=12, facecolors="white", edgecolors=INK, linewidths=0.5, zorder=5)
        if role == "offline":
            c.text(xi, base.mean() + mis.mean() / 2, f"{mis.mean():.2f}", ha="center", va="center", fontsize=8.5,
                   color="white", fontweight="bold", zorder=6)
            c.text(xi, base.mean() + mis.mean() + miss.mean() / 2, f"{miss.mean():.2f}", ha="center", va="center",
                   fontsize=8.5, color="white", fontweight="bold", zorder=6)
        n_more = int((mis > miss).sum())
        c.text(xi, tot.mean() + 0.012, f"{n_more} of {len(g)}", ha="center", va="bottom",
               fontsize=8, color=INK2)
    c.set_xticks(x + 0.2, [lab for *_, lab in groups])
    c.set_xlim(-0.5, 4.8)
    c.tick_params(axis="x", labelsize=7.8)
    c.set_ylabel("online loss, $q = 0.5$")
    c.set_ylim(0, 0.53)
    c.grid(True, axis="y", color=GRID, linewidth=0.4)
    panel_title(c, "b", "faultloc picks, misread and missing evidence")
    c.title.set_fontsize(9)
    loss_key = [Patch(color=MISSING, label="missing evidence"), Patch(color=MISUSE, label="misread evidence"),
                Patch(color=BAYES_PAIR, label="Bayes pair $L_{oo}$"),
                Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4, label="one seed (total)")]
    # 2026-11-18: key for (b) above the figure's right half, outside the plot; the space it reserves spans the
    # whole row, so the titles of (a) and (b) stay aligned
    fig2.legend(handles=loss_key, loc="outside upper right", ncol=4, frameon=False, fontsize=8, handlelength=1.0,
                handletextpad=0.35, columnspacing=0.9, borderaxespad=0.1)
    sentence_case(fig2).savefig(OUT / "fig_e2_swap.pdf")

# consistency check: validation argmin picks match the analysis' plain picks
for env, _ in ENVS:
    for s, g in df[df.env == env].groupby("seed"):
        o = g.loc[g.off.idxmin()]
        n = g.loc[g.on.idxmin()]
        for selector, pick in (("S1_offline_curve", o), ("oracle_online", n)):
            expected = s50[(s50.pool == "e2") & (s50.env == env) & (s50.group == s) &
                           (s50.selector == selector)].plain_pick.item()
            actual = f"{pick.recipe}__s{s}-c{pick.ckpt:.2f}"
            assert actual == expected, (env, s, selector, actual, expected)
        print(env, s, f"offline {o.recipe}-c{o.ckpt:.2f}", f"online {n.recipe}-c{n.ckpt:.2f}")
print("wrote", OUT / "fig_e2_ft.pdf")
