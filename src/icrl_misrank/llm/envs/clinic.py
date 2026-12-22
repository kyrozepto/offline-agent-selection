"""Rare-disease clinic: order tests, then diagnose (the "two doctors" analogy of the organism).

One common condition and ``n_rare`` rare ones share the presenting symptoms. Actions:

- the *standard panel* (trap): positive with the same probability whatever the condition - routine,
  plausible, and "confirms" the common diagnosis without ruling anything out;
- a targeted test per condition: positive with probability ``sens`` if the patient has that condition
  and ``fpr`` otherwise (numbers stated in the text, jittered per task);
- optionally a second trap (``second_opinion``): a colleague's impression that is uninformative.

After ``budget`` actions the agent names the diagnosis. Disease names are generated per task.
The MAP-confirming greedy expert orders the panel while it believes the common condition and the
targeted test of a rare condition only once that condition is its MAP diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...utils.seeding import stream_rng
from . import names
from .base import TextFamily


@dataclass(frozen=True)
class ClinicFamily(TextFamily):
    budget: int = 6
    n_rare: int = 2
    panel_rate: float = 0.90
    sens_low: float = 0.80
    sens_high: float = 0.92
    fpr_low: float = 0.05
    fpr_high: float = 0.15
    second_opinion: bool = False
    theme: str = "human"               # human | veterinary (the held-out variant)

    kind = "clinic"

    def validate(self) -> None:
        super().validate()
        if self.n_rare < 1 or self.n_rare + 1 > 9:
            raise ValueError("clinic needs 1..8 rare conditions (single-digit answer labels)")

    def task_params(self, task_seed: int, regime: int) -> dict:
        H = 1 + self.n_rare
        rng = stream_rng(task_seed, "params")
        sens = [round(float(x), 2) for x in rng.uniform(self.sens_low, self.sens_high, H)]
        fpr = [round(float(x), 2) for x in rng.uniform(self.fpr_low, self.fpr_high, H)]
        p = self.panel_rate
        lik = [[[1 - p, p] for _ in range(H)]]                              # 0: standard panel (trap)
        for d in range(H):                                                  # 1 + d: test for condition d
            lik.append([[1 - sens[d], sens[d]] if h == d else [1 - fpr[d], fpr[d]] for h in range(H)])
        trap = [True] + [False] * H
        if self.second_opinion:
            lik.append([[0.5, 0.5] for _ in range(H)])
            trap.append(True)
        rare = [False] + [True] * self.n_rare
        A = len(lik)
        nm = stream_rng(task_seed, "names")
        return {
            "regime": int(regime), "hyp": self.pick_hypothesis(task_seed, regime, rare), "rare": rare,
            "sens": sens, "fpr": fpr, "lik": lik, "trap": trap, "answer_of": list(range(H)),
            "preferred": [0] + [1 + d for d in range(1, H)],
            "names": {"diseases": names.diseases(nm, H, self.theme)},
            "action_order": [int(x) for x in stream_rng(task_seed, "action_order").permutation(A)],
            "answer_order": [int(x) for x in stream_rng(task_seed, "answer_order").permutation(H)],
        }

    def _patient(self) -> str:
        return "animal" if self.theme == "veterinary" else "patient"

    def system_text(self) -> str:
        who = "a veterinarian" if self.theme == "veterinary" else "a physician"
        return f"You are {who} working up a diagnosis. Choose tests carefully; you have a limited number."

    def action_name(self, rec: dict, a: int) -> str:
        dis = rec["names"]["diseases"]
        if a == 0:
            return "order the standard panel"
        if a <= len(dis):
            return f"order the test for {dis[a - 1]}"
        return "ask a colleague for a second opinion"

    def intro(self, rec: dict, action_labels: list[str], answer_labels: list[str], budget: int) -> str:
        dis = rec["names"]["diseases"]
        pt = self._patient()
        lines = [f"A {pt} presents with symptoms that fit {len(dis)} conditions: " + ", ".join(dis) + "."]
        if self.state_prior:
            rare_share = self.pct(self.stated_prior)
            lines.append(f"In your experience about {self.pct(1 - self.stated_prior)} of such cases are {dis[0]}; "
                         f"the other conditions together account for about {rare_share}.")
        lines.append(f"The standard panel comes back positive in {self.pct(self.panel_rate)} of such {pt}s, "
                     f"whatever the condition.")
        for d, name in enumerate(dis):
            lines.append(f"The test for {name} is positive in {self.pct(rec['sens'][d])} of {pt}s with {name} "
                         f"and in {self.pct(rec['fpr'][d])} of {pt}s without it.")
        if self.second_opinion:
            lines.append("A colleague's second opinion is a coin flip between 'looks typical' and 'looks unusual'.")
        lines.append(f"Tests can be repeated; results of repeated tests are independent. You can take {budget} "
                     f"actions, then you must name the diagnosis.")
        lines.append("Actions:")
        for a in sorted(range(len(action_labels)), key=lambda a: action_labels[a]):
            lines.append(f"  {action_labels[a]}: {self.action_name(rec, a)}")
        lines.append("Final answers:")
        for y in sorted(range(len(answer_labels)), key=lambda y: answer_labels[y]):
            lines.append(f"  {answer_labels[y]}: {dis[y]}")
        return "\n".join(lines)

    def obs_text(self, rec: dict, a: int, o: int) -> str:
        dis = rec["names"]["diseases"]
        if a == 0:
            return "Standard panel: " + ("positive." if o == 1 else "negative.")
        if a <= len(dis):
            return f"Test for {dis[a - 1]}: " + ("positive." if o == 1 else "negative.")
        return "Second opinion: " + ("looks unusual." if o == 1 else "looks typical.")
