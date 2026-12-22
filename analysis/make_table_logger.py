"""Format the logger table for the appendix."""
from pathlib import Path

import pandas as pd

TABLES = Path("tables/logger_sweep_e2ext")
NAME = {"search": "search", "random": "random", "qlearner": "Q-learner", "mix": "mixed", "uniform": "uniform",
        "greedy": "greedy", "infogain": "info-gain"}


def main():
    summ = pd.read_csv(TABLES / "summary.csv")

    def num(x: float, estimate: bool = True) -> str:
        """Two decimals; an estimate keeps a third when rounding would land on the 0.10 threshold. TeX minus signs."""
        near = estimate and round(abs(x), 2) == 0.10 and abs(abs(x) - 0.10) > 1e-9
        s = f"{x:.3f}" if near else f"{x:.2f}"
        s = "0.00" if s in ("-0.00", "-0.000") else s
        return s.replace("-", "$-$")

    lines = []
    for env, label in (("darkroom", "Dark Room DPT"), ("faultloc", "Fine-tuned \\env{faultloc}"),
                       ("clinic", "Fine-tuned \\env{clinic}"), ("text_bandit", "Fine-tuned \\env{text bandit}")):
        k = int(summ[summ.env == env].n_groups.max())
        label = f"{label} ({k} seeds)" + ("$^\\dagger$" if env in ("clinic", "text_bandit") else "")
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
        c = summ[(summ.env == env) & (summ.score == "curve")]
        f = summ[(summ.env == env) & (summ.score == "full")].set_index("logger")
        for r in c.itertuples():
            mark = " (paper)" if r.logger in ("search", "uniform") else ""
            lines.append(f"{NAME[r.logger]}{mark} & {num(r.excess)} & [{num(r.lo, False)}, {num(r.hi, False)}] & {r.groups_above}/{r.n_groups} & "
                         f"{num(r.regret)} & {num(r.kendall_tau, False)} & {num(r.reliability, False)} & {num(f.loc[r.logger, 'excess'])} \\\\")
        lines.append("\\addlinespace[2pt]")
    (TABLES / "summary.tex").write_text("\n".join(lines[:-1]) + "\n")


if __name__ == "__main__":
    main()
