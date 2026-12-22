"""Typography and labels shared by the workshop's generated figures."""

import os
import re

import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
ENV_LABEL = {
    "faultloc": "faultloc",
    "clinic": "clinic",
    "text_bandit": "text bandit",
    "clinic_heldout": "vet clinic",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.titlelocation": "left",
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5,
        "lines.linewidth": 1.3,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# Sentence case for every figure string (paper convention, as in the tables). Environment names keep their
# lowercase form, as in the text (\env{...}), and so do variables ("n = 75", "q = 0.5") and math.
LOWERCASE_NAMES = ("faultloc", "clinic", "text bandit", "text_bandit", "vet clinic", "death process", "death\nprocess",
                   "dugongs", "peregrines", "irt", "location finding", "hyperbolic", "mini 3.8b")
_PANEL = re.compile(r"^(\([a-z]\)\s*)(.*)$", re.S)
_VARIABLE = re.compile(r"^[A-Za-z]\s*[=<>≤≥]")


def _sentence(s: str) -> str:
    m = _PANEL.match(s)
    prefix, body = (m.group(1), m.group(2)) if m else ("", s)
    if (not body or not body[0].isalpha() or not body[0].islower() or _VARIABLE.match(body)
            or body.lower().startswith(LOWERCASE_NAMES)):
        return s
    return prefix + body[0].upper() + body[1:]


def sentence_case(fig):
    """Capitalize the first word of every title, axis label, legend entry, tick label and annotation."""
    for ax in fig.get_axes():           # category tick labels are redrawn from the formatter, so change it there
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                fmt.seq = [_sentence(s) for s in fmt.seq]
            elif isinstance(fmt, FuncFormatter) and not getattr(fmt, "_sentence_case", False):
                fmt.func = (lambda f: lambda x, pos=None: _sentence(f(x, pos)))(fmt.func)
                fmt._sentence_case = True
    for t in fig.findobj(Text):
        s = t.get_text()
        new = _sentence(s)
        if new != s:
            t.set_text(new)
            if os.environ.get("FIG_CASE_LOG"):
                print(f"[case] {s!r} -> {new!r}")
        if s.strip() and t.get_fontsize() < MIN_FONT:      # 2026-11-18 review: legible at print size
            t.set_fontsize(MIN_FONT)
    for ax in fig.get_axes():                             # tick labels are created at draw time, so set their size
        ax.tick_params(axis="both", which="both", labelsize=max(MIN_FONT, ax.xaxis.get_ticklabels()[0].get_fontsize()
                                                                   if ax.xaxis.get_ticklabels() else MIN_FONT))
    bold_panel_letters(fig)
    return fig


def bold_panel_letters(fig):
    """Set the "(a)" of every panel title in bold, as in the TikZ figures (methods, tasks, prompts)."""
    for ax in fig.get_axes():
        for t in (ax._left_title, ax.title):             # edit in place to keep the colour, size and pad
            s = t.get_text()
            m = _PANEL.match(s)
            if m and "mathbf" not in s:
                t.set_text(r"$\mathbf{" + m.group(1).strip() + "}$ " + m.group(2))


MIN_FONT = 7.2   # figures are drawn at their printed width (6.9 in or 3.35 in), so this prints at about 7 pt or more


def panel_title(ax, letter, title):
    ax.set_title(f"({letter}) {title}", color=INK, pad=4, loc="left",
                 fontsize=8.5, fontweight="normal")


def outside_legend(figure, handles, *, ncol, **kwargs):
    """Reserve space above the axes for a Figure or SubFigure legend."""
    style = dict(frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=1.0, labelspacing=0.25,
                 borderaxespad=0.2)
    style.update(kwargs)                # callers may override the spacing (narrow subfigures) or the location
    style.setdefault("loc", "outside upper center")
    return figure.legend(handles=handles, ncol=ncol, **style)
