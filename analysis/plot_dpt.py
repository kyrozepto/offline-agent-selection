"""Paper figures. Inputs: the DPT study’s saved tables (runs/dpt_summary) and, for the
per-seed scatter, the per-task outputs (directory passed as argv[1], same layout as verify_dpt.py).
Writes figures/*.pdf. Use --mechanism-only to regenerate Figure 10
from the committed summary tables without replacing the per-seed scatter."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from scipy.spatial import ConvexHull
from figure_style import apply_style, outside_legend, panel_title, sentence_case

REPO = Path(__file__).resolve().parents[1]
TAB = REPO / "runs/dpt_summary"
OUT = REPO / "figures"
OUT.mkdir(exist_ok=True)
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "--mechanism-only" else None

BLUE, ORANGE, AQUA, MAG, NAVY = "#2a78d6", "#eb6834", "#1baf7a", "#b0256f", "#1f3f73"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
RECIPE = {"dpt": ("mixed data", BLUE), "dpt_episodic": ("random-action data", AQUA),
          "dpt_random": ("random-action data", AQUA), "dpt_learners": ("learner trajectories", ORANGE)}

apply_style()


def per_seed_scores(fam):
    cols = {"darkroom": ["offline_loss_E1", "offline_loss_E3", "offline_loss_E10"],
            "bandit": ["offline_loss_L16", "offline_loss_L64", "offline_loss_L128"]}[fam]
    rows = []
    for d in RAW.glob(f"{fam}__*__s*"):
        _, method, s = d.name.split("__")
        st = pd.read_csv(d / "selection_tasks.csv.gz")
        st = st[st.split == "valid"]
        c = [x for x in cols if x in st.columns]
        for ck, g in st.groupby("checkpoint"):
            rows.append(dict(method=method, seed=int(s[1:]), ckpt=ck,
                             off=g[c].mean(axis=1).mean(), on=g.online_terminal_loss.mean()))
    return pd.DataFrame(rows)


def draw_log_hull(ax, x, y, color, alpha=0.11):
    """Draw a soft convex hull in (log10(x), y) coordinates for visual cluster grouping."""
    pts = np.column_stack([np.log10(np.asarray(x, dtype=float)), np.asarray(y, dtype=float)])
    if len(pts) < 3:
        return
    try:
        hull = ConvexHull(pts)
        verts = pts[hull.vertices]
        center = verts.mean(axis=0)
        padded = center + 1.12 * (verts - center)
        poly_xy = np.column_stack([10.0 ** padded[:, 0], padded[:, 1]])
        ax.add_patch(Polygon(poly_xy, closed=True, facecolor=color, edgecolor=color,
                             alpha=alpha, lw=0.5, zorder=2))
    except Exception:
        pass


if RAW is not None:
    # Figure 3: offline score vs online loss, every candidate of every seed.
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.22), sharey=True)
    for ax, fam, tag, title in zip(axes, ["darkroom", "bandit"], "ab", ["Dark Room", "Bandit"]):
        df = per_seed_scores(fam)
        # Soft background band above 0.50 (rare-task failure level)
        ax.axhspan(0.485, 0.64, color=ORANGE, alpha=0.055, lw=0, zorder=0)
        for method, g in df.groupby("method"):
            lab, col = RECIPE[method]
            if fam == "bandit" or method == "dpt_learners":
                draw_log_hull(ax, g.off, g.on, col, alpha=0.11)
            elif method == "dpt_episodic":
                draw_log_hull(ax, g.off, g.on, col, alpha=0.07)
            ax.scatter(g.off, g.on, s=16, color=col, alpha=0.88, linewidths=0.45, edgecolors="white",
                       label=lab, zorder=3)
        # mark each seed's offline and online pick
        for s, g in df.groupby("seed"):
            o = g.loc[g.off.idxmin()]
            n = g.loc[g.on.idxmin()]
            ax.scatter([o.off], [o.on], s=32, facecolors="none", edgecolors=INK, linewidths=0.8, zorder=4)
            ax.scatter([n.off], [n.on], s=44, marker="s", facecolors="none", edgecolors=INK, linewidths=0.75, zorder=4)
        ax.set_xscale("log")
        panel_title(ax, tag, title)
        ax.grid(True, color=GRID, linewidth=0.4)
        ax.axhline(0.5, color=INK2, linewidth=0.65, linestyle=(0, (3, 2)), zorder=1)
        ax.set_xlabel("supplied-history loss (offline)")
        if fam == "darkroom":
            ax.set_xlim(5e-5, 0.7)
            ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
            # Annotate the selection gap between offline picks (~0.51) and online picks (~0.01)
            ax.annotate("", xy=(2.2e-4, 0.03), xytext=(2.2e-4, 0.48),
                        arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=0.9, shrinkA=0, shrinkB=0), zorder=5)
            ax.text(3.1e-4, 0.255, "online gap\n+0.51\n(5/5 seeds)", fontsize=6, color="#c24619",
                    fontweight="bold", va="center", ha="left",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=ORANGE, alpha=0.92, lw=0.45),
                    zorder=5)
        else:
            ax.set_xlim(9e-4, 1.1e-1)
            ax.set_xticks([1e-3, 1e-2, 1e-1])
            ax.text(0.96, 0.46, "selectors agree\nonline gap +0.01", transform=ax.transAxes,
                    fontsize=6, color=NAVY, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=GRID, alpha=0.92, lw=0.45),
                    zorder=5)
    axes[0].set_ylabel("self-collected loss (online)")
    axes[0].set_ylim(-0.03, 0.63)
    hs = [Line2D([], [], marker="o", ls="", color=c, markersize=4.2, label=l) for l, c in
          [("learner trajectories", ORANGE), ("mixed data", BLUE), ("random-action data", AQUA)]]
    hs += [Line2D([], [], marker="o", ls="", mfc="none", mec=INK, markersize=5, label="offline pick"),
           Line2D([], [], marker="s", ls="", mfc="none", mec=INK, markersize=5.5, label="online pick"),
           Line2D([], [], color=INK2, lw=0.65, ls=(0, (3, 2)), label="fails every rare task")]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.15,
               columnspacing=0.8, labelspacing=0.18, bbox_to_anchor=(0.52, 1.0))
    fig.tight_layout(pad=0.35, w_pad=0.75, rect=(0, 0, 1, 0.80))
    sentence_case(fig).savefig(OUT / "fig_scatter.pdf")
    plt.close(fig)


# Figure 10: (a) budget-matched fork effects; (b) selection effect vs test shift.
h2 = pd.read_csv(TAB / "h2_intervention_effects_vs_control.csv")
h1 = pd.read_csv(TAB / "h1_selection_effect__terminal_loss.csv")
h1_seeds = pd.read_csv(TAB / "h1_per_seed_choices.csv")
fig = plt.figure(figsize=(6.9, 2.08), layout="constrained")
# 2026-11-18: (a) and (b) get their own legends, each above its panel
sub_a, sub_b = fig.subfigures(1, 2, width_ratios=[1.28, 1], wspace=0.04)
a, b = sub_a.subplots(), sub_b.subplots()
branches = [("explore_retain", "explore,\nkeep obs."), ("explore_drop", "explore,\ndrop obs."),
            ("control_mask", "mask\nown obs."), ("redundant", "redundant\nblock")]
sets = [("darkroom", "dpt_learners", "Dark Room, learner trajectories", ORANGE),
        ("bandit", "dpt", "Bandit, mixed data", BLUE)]
x = np.arange(len(branches))
w = 0.36
rng = np.random.default_rng(42)
for k, (fam, m, lab, col) in enumerate(sets):
    r = h2[(h2.family == fam) & (h2.method == m) & (h2.split == "test_q50") & (h2.metric == "terminal_loss")]
    r = r.set_index("branch").loc[[bb for bb, _ in branches]]
    xpos = x + (k - 0.5) * w
    a.bar(xpos, r["mean"], w * 0.90, color=col, alpha=0.90, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
    a.errorbar(xpos, r["mean"], yerr=[r["mean"] - r["lo"], r["hi"] - r["mean"]],
               fmt="none", ecolor=INK, elinewidth=0.7, capsize=2.0, zorder=5)
    # Overlay individual seed dots
    for xi, sv_str in zip(xpos, r["seed_values"]):
        sv = json.loads(sv_str)
        jitter = rng.uniform(-0.055, 0.055, size=len(sv))
        a.scatter(xi + jitter, sv, s=9, color="white", edgecolors=INK, linewidths=0.45, alpha=0.85, zorder=4)
    if fam == "darkroom":
        for xi, v, hi, sv_str in zip(xpos, r["mean"], r["hi"], r["seed_values"]):
            top_sv = max(json.loads(sv_str))
            a.text(xi, v - 0.032 if v < -0.1 else max(hi, top_sv, 0) + 0.020,
                   (f"{v:+.2f}".replace("-", "−") if abs(v) >= 0.005 else "≈0"),
                   ha="center", va="top" if v < -0.1 else "bottom", fontsize=6.5, color=INK, fontweight="bold")
    elif fam == "bandit":
        # Label the significant bandit keep-obs effect (-0.294)
        v0 = r["mean"].iloc[0]
        lo0 = min(r["lo"].iloc[0], min(json.loads(r["seed_values"].iloc[0])))   # below the CI and every seed dot
        a.text(xpos[0], lo0 - 0.025, f"{v0:+.2f}".replace("-", "−"),
               ha="center", va="top", fontsize=6.5, color=BLUE, fontweight="bold")
a.text(0.98, 0.10, "Dark Room info. contrast: −0.51 [−0.52, −0.50]", transform=a.transAxes,
       fontsize=6, color=INK2, ha="right", va="bottom",
       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=GRID, lw=0.45, alpha=0.92), zorder=5)
a.set_ylim(-0.63, 0.14)
a.axhline(0, color=INK2, linewidth=0.65)
a.set_xticks(x)
a.set_xticklabels([t for _, t in branches], fontsize=6.8)
a.set_ylabel("change in terminal loss\nvs. unchanged branch")
a.grid(True, axis="y", color=GRID, linewidth=0.4)
panel_title(a, "a", "Budget-matched history intervention")

qs = [0.05, 0.5, 0.95]
splits = ["test_q05", "test_q50", "test_q95"]
b.axhspan(-0.05, 0.10, color=GRID, alpha=0.22, lw=0, zorder=0)
b.plot([0, 0.95], [0, 0.95], color=INK2, linewidth=0.65, linestyle=(0, (3, 2)), zorder=1)
for fam, lab, col in [("darkroom", "Dark Room", ORANGE), ("bandit", "Bandit", BLUE)]:
    r = h1[(h1.family == fam) & (h1.method == "dpt_pool")].set_index("split").loc[splits]
    b.plot(qs, r["mean"], color=col, marker="o", markersize=4.0, linewidth=1.5, label=lab, zorder=4)
    b.fill_between(qs, r["boot_lo"], r["boot_hi"], color=col, alpha=0.18, linewidth=0, zorder=2)
    # Plot individual seed points
    hs_fam = h1_seeds[(h1_seeds.family == fam) & (h1_seeds.method == "dpt_pool")]
    for qv, sp in zip(qs, splits):
        vals = hs_fam[hs_fam.split == sp]["effect"].to_numpy()
        b.scatter(np.full_like(vals, qv) + rng.uniform(-0.012, 0.012, len(vals)), vals,
                  s=9, color=col, alpha=0.55, edgecolors="white", linewidths=0.3, zorder=3)
    if fam == "darkroom":
        for qv, mv in zip(qs, r["mean"]):
            b.annotate(f"{mv:.2f}", (qv, mv), xytext=(0, 6 if qv < 0.9 else -10),
                       textcoords="offset points", ha="center", fontsize=6, color="#c24619", fontweight="bold")
b.axhline(0.10, color=INK2, linewidth=0.65, linestyle=(0, (1, 2)))
b.set_xticks(qs)
b.set_xticklabels(["0.05\n(train)", "0.5", "0.95"])
b.set_xlim(0, 1.02)
b.set_ylim(-0.04, 1.04)
b.set_xlabel("rare-task share at test")
b.set_ylabel("online loss gap\nof offline pick")
b.grid(True, color=GRID, linewidth=0.4)
panel_title(b, "b", "Effect of task-frequency shift")
keys_a = [Patch(color=color, label=label) for _, _, label, color in sets]
keys_a += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=3.5, label="one seed")]
keys_b = [Line2D([], [], color=color, marker="o", ms=3.5, label=label.split(",")[0]) for _, _, label, color in sets]
keys_b += [Line2D([], [], color=INK2, lw=0.65, ls=(0, (3, 2)), label="online gap = $q$"),
           Line2D([], [], color=INK2, lw=0.65, ls=(0, (1, 2)), label="0.10 threshold")]
outside_legend(sub_a, keys_a, ncol=3)
outside_legend(sub_b, keys_b, ncol=4, columnspacing=0.7, handlelength=1.6)
sentence_case(fig).savefig(OUT / "fig_mechanism.pdf")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
