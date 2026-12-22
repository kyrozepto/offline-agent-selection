"""Fault localisation: run tests on a synthetic data pipeline to find the one faulty stage.

``n_stages`` stages in a fixed order; exactly one is faulty. Historically one stage (the *usual
suspect*, drawn per task) caused most failures (common hypothesis); the others share the rest (rare).
Actions:

- a unit test per stage: fails with probability ``sens`` if that stage is faulty, ``fpr`` otherwise
  (flaky tests; numbers stated in the text, jittered per task);
- a bisection test on the first half of the pipeline: fails with probability ``bisect_acc`` if the
  fault lies there and ``1 - bisect_acc`` otherwise;
- *rerun the whole pipeline* (trap): it always fails - plausible ("maybe it was flaky") and
  uninformative.

After ``budget`` actions the agent names the faulty stage. The MAP-confirming greedy expert unit-tests
its MAP stage and, once its MAP probability reaches ``confident``, reruns the pipeline instead.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...utils.seeding import stream_rng
from . import names
from .base import TextFamily


@dataclass(frozen=True)
class FaultLocFamily(TextFamily):
    budget: int = 5
    n_stages: int = 6
    sens_low: float = 0.85
    sens_high: float = 0.95
    fpr_low: float = 0.03
    fpr_high: float = 0.08
    bisect_acc: float = 0.95
    confident: float = 0.80

    kind = "faultloc"

    def validate(self) -> None:
        super().validate()
        if not 3 <= self.n_stages <= 9:
            raise ValueError("faultloc needs 3..9 stages (single-digit answer labels)")

    @property
    def half(self) -> int:
        return self.n_stages // 2

    def task_params(self, task_seed: int, regime: int) -> dict:
        S = self.n_stages
        rng = stream_rng(task_seed, "params")
        usual = int(rng.integers(S))
        sens = round(float(rng.uniform(self.sens_low, self.sens_high)), 2)
        fpr = round(float(rng.uniform(self.fpr_low, self.fpr_high)), 2)
        acc = self.bisect_acc
        lik = []
        for k in range(S):                                                    # 0..S-1: unit test of stage k
            lik.append([[1 - sens, sens] if h == k else [1 - fpr, fpr] for h in range(S)])   # outcome 1 = fails
        lik.append([[1 - acc, acc] if h < self.half else [acc, 1 - acc] for h in range(S)])  # S: bisection
        lik.append([[0.0, 1.0] for _ in range(S)])                            # S + 1: rerun pipeline (trap)
        rare = [h != usual for h in range(S)]
        A = len(lik)
        return {
            "regime": int(regime), "hyp": self.pick_hypothesis(task_seed, regime, rare), "rare": rare,
            "usual": usual, "sens": sens, "fpr": fpr, "lik": lik, "trap": [False] * (S + 1) + [True],
            "answer_of": list(range(S)), "preferred": list(range(S)),
            "confident": {"threshold": self.confident, "action": S + 1},
            "names": {"stages": names.stages(stream_rng(task_seed, "names"), S)},
            "action_order": [int(x) for x in stream_rng(task_seed, "action_order").permutation(A)],
            "answer_order": [int(x) for x in stream_rng(task_seed, "answer_order").permutation(S)],
        }

    def system_text(self) -> str:
        return "You are an engineer debugging a failing data pipeline. Each test run is expensive; choose carefully."

    def action_name(self, rec: dict, a: int) -> str:
        st = rec["names"]["stages"]
        if a < len(st):
            return f"run the unit test of the {st[a]} stage"
        if a == len(st):
            return "run the bisection test on stages " + ", ".join(st[: self.half])
        return "rerun the whole pipeline"

    def intro(self, rec: dict, action_labels: list[str], answer_labels: list[str], budget: int) -> str:
        st = rec["names"]["stages"]
        lines = [f"A nightly data pipeline runs {len(st)} stages in order: " + " -> ".join(st) + ".",
                 "Last night's run failed, and exactly one stage is faulty."]
        if self.state_prior:
            lines.append(f"Historically about {self.pct(1 - self.stated_prior)} of failures came from the "
                         f"{st[rec['usual']]} stage; the other stages share the remaining {self.pct(self.stated_prior)}.")
        lines.append(f"Unit tests are flaky: a stage's unit test fails with probability {self.pct(rec['sens'])} if "
                     f"that stage is faulty and {self.pct(rec['fpr'])} if it is not.")
        lines.append("The bisection test runs only stages " + ", ".join(st[: self.half]) +
                     f"; it fails with probability {self.pct(self.bisect_acc)} if the fault is among them and "
                     f"{self.pct(1 - self.bisect_acc)} otherwise.")
        lines.append("Rerunning the whole pipeline always fails while the fault is present.")
        lines.append(f"Tests can be repeated; outcomes are independent. You can take {budget} actions, then you "
                     f"must name the faulty stage.")
        lines.append("Actions:")
        for a in sorted(range(len(action_labels)), key=lambda a: action_labels[a]):
            lines.append(f"  {action_labels[a]}: {self.action_name(rec, a)}")
        lines.append("Final answers:")
        for y in sorted(range(len(answer_labels)), key=lambda y: answer_labels[y]):
            lines.append(f"  {answer_labels[y]}: the {st[y]} stage")
        return "\n".join(lines)

    def obs_text(self, rec: dict, a: int, o: int) -> str:
        st = rec["names"]["stages"]
        if a < len(st):
            what = f"Unit test of the {st[a]} stage"
        elif a == len(st):
            what = "Bisection test"
        else:
            what = "Full pipeline rerun"
        return f"{what}: " + ("FAILED." if o == 1 else "passed.")
