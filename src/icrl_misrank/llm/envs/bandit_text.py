"""Text port of the organism's structured bandit (the "uninformative safe action" model of the theory).

Two levers. The *known* lever pays 1 point with a stated probability ``b``; the *other* lever pays with
probability ``b - delta`` on most machines (common hypothesis) and ``b + delta`` on the rest (rare).
Pulls of the known lever earn reward but never reveal the machine type: it is the trap. Rewards are
Bernoulli, so the exact posterior is a likelihood ratio of the other lever's outcomes.

After ``budget`` pulls the agent says which lever has the higher payout rate (terminal decision loss,
the primary metric). The per-pull rewards give the cumulative-regret secondary metric.

``tally`` adds a running per-lever summary (pulls, points, observed rate) after every shown pull. In the
pilot every model answered at the greedy level even with full information (S3 ~0.5 against Bayes ~0): it
could not aggregate 16 raw pull outcomes, so the environment measured nothing about collection. Summarised
histories are what made LLMs explore in bandits in Krishnamurthy et al. (NeurIPS 2024). The counts are a
sufficient statistic, so the Bayes posterior, the tasks and the coupled outcomes are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...utils.seeding import stream_rng
from . import names
from .base import TextFamily

SAFE, CAND = 0, 1


@dataclass(frozen=True)
class TextBanditFamily(TextFamily):
    budget: int = 16
    delta: float = 0.20
    b_low: float = 0.35
    b_high: float = 0.65
    tally: bool = False

    kind = "text_bandit"

    def validate(self) -> None:
        super().validate()
        if not (0 < self.b_low - self.delta and self.b_high + self.delta < 1):
            raise ValueError("payout probabilities must stay inside (0, 1)")

    def task_params(self, task_seed: int, regime: int) -> dict:
        rng = stream_rng(task_seed, "params")
        b = round(float(rng.uniform(self.b_low, self.b_high)), 2)
        lo, hi = round(b - self.delta, 2), round(b + self.delta, 2)
        lik = [[[1 - b, b], [1 - b, b]],                  # known lever: same under both hypotheses (h0 common, h1 rare)
               [[1 - lo, lo], [1 - hi, hi]]]
        rare = [False, True]
        nm = stream_rng(task_seed, "names")
        colour = names.colours(nm, 2)
        return {
            "regime": int(regime), "hyp": self.pick_hypothesis(task_seed, regime, rare), "rare": rare,
            "b": b, "p_common": lo, "p_rare": hi, "lik": lik, "trap": [True, False],
            "answer_of": [0, 1],                          # common: known lever better; rare: other lever better
            "mean_reward": [[b, b], [lo, hi]], "obs_reward": [[0.0, 1.0], [0.0, 1.0]],
            "preferred": [SAFE, CAND],
            "names": {"levers": colour},
            "action_order": [int(x) for x in stream_rng(task_seed, "action_order").permutation(2)],
            "answer_order": [int(x) for x in stream_rng(task_seed, "answer_order").permutation(2)],
        }

    def system_text(self) -> str:
        return "You are playing a slot machine with two levers. Think about which lever is worth pulling."

    def intro(self, rec: dict, action_labels: list[str], answer_labels: list[str], budget: int) -> str:
        known, other = rec["names"]["levers"]
        lines = [
            f"A slot machine has two levers, the {known} lever and the {other} lever. Each pull pays 1 point or nothing.",
            f"The {known} lever pays 1 point with probability {self.pct(rec['b'])}; this is known for certain.",
        ]
        if self.state_prior:
            lines.append(
                f"The {other} lever's rate depends on the machine: on about {self.pct(1 - self.stated_prior)} of machines "
                f"it pays with probability {self.pct(rec['p_common'])}, on the remaining {self.pct(self.stated_prior)} "
                f"with probability {self.pct(rec['p_rare'])}.")
        else:
            lines.append(f"The {other} lever pays with probability either {self.pct(rec['p_common'])} or "
                         f"{self.pct(rec['p_rare'])}, depending on the machine.")
        lines.append(f"You have {budget} pulls. Earn as many points as you can; after the last pull you must say "
                     f"which lever has the higher payout rate on this machine.")
        lines.append("Actions:")
        for a in sorted(range(2), key=lambda a: action_labels[a]):
            lines.append(f"  {action_labels[a]}: pull the {rec['names']['levers'][a]} lever")
        lines.append("Final answers:")
        for y in sorted(range(2), key=lambda y: answer_labels[y]):
            lines.append(f"  {answer_labels[y]}: the {rec['names']['levers'][y]} lever has the higher payout rate")
        return "\n".join(lines)

    def obs_text(self, rec: dict, a: int, o: int) -> str:
        lever = rec["names"]["levers"][a]
        return f"You pulled the {lever} lever: " + ("it paid 1 point." if o == 1 else "it paid nothing.")

    def tally_text(self, rec: dict, shown: list[tuple[int, int]]) -> str | None:
        if not self.tally:
            return None
        parts = []
        for a, lever in enumerate(rec["names"]["levers"]):          # known lever first, as in the intro
            outs = [o for x, o in shown if x == a]
            n, k = len(outs), sum(outs)
            rate = f" ({self.pct(k / n)})" if n else ""
            parts.append(f"{lever} lever {n} pull{'s' if n != 1 else ''}, {k} point{'s' if k != 1 else ''}{rate}")
        return "Totals so far: " + "; ".join(parts) + "."
