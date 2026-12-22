# Logger sweep, reference-prior swap and executed halving

Committed 2026-11-05, before any of these runs. **Exploratory and post hoc.** It answers review points W4, W5 and W6
(`paper/workshop/REVISION_PLAN.md`). It adds nothing to the confirmatory results, and the preregistered H1 estimates
stay as they are. The picks and test results of the existing pools are already known, so this file fixes the analysis,
not the blindness. `protocol/llm/protocol.yaml` and all locks are unchanged. Every number below is reported, including
loggers that change nothing and any run that fails.

## 1. Logger sweep (W4)

Question: is the failure tied to one supplied-history distribution, or to collection behaviour no supplied history
shows?

| Pool | Candidates | Loggers | Tasks |
|---|---|---|---|
| Dark Room DPT | 45 checkpoints: `dpt`, `dpt_episodic`, `dpt_learners` x 5 seeds x 3 | `search` (current), `random`, `qlearner`, `mix` | 1000 validation |
| Fine-tuned LLM | 36 checkpoints, 3 environments | `uniform` (current), `infogain`, `greedy`, `mix` | 150 validation |

Dark Room: `random` is uniform actions, `qlearner` the first 10 episodes of the tabular Q-learning teachers, `mix` each
task-episode independently a search tour or a uniform episode. LLM: `infogain` is `bayes_infogain_q0.5`, `greedy` is
`bayes_greedy_q0.05_e0.2` (the sft_greedy expert), `mix` is `bayes_infogain_q0.5_e0.5`. Fixed before the run, none tuned.
Loggers never depend on a candidate. History lengths and curve weights match the existing S1 and Protocol B.

No sweep job reads a final split. Each logger's score only replaces the validation offline score. The test losses of
the resulting picks are the ones already on disk (`A.csv.gz`, `online_test_q50.csv.gz`).

Primary score: `offline_curve`, the existing mean over history lengths. Secondary: the full-length score.

For each logger and selection group (Dark Room seed; LLM environment x seed), report:

- split-half reliability of the score over tasks (Spearman-Brown, as in `analyze_instrument.py`);
- Kendall tau between the score and online test loss at q = 0.50;
- excess: test loss of the logger's pick minus that of the online pick, by seed and paired over seeds with the
  interval type used for that pool in the paper;
- regret: test loss of the pick minus that of the best test candidate.

Reading rule, fixed now, at the paper's 0.10 threshold:

- Dark Room: excess >= 0.10 under `random`, `qlearner` and `mix` supports "omitted collection". Excess < 0.10 under any
  of them means the failure depends on the supplied-history distribution, for that logger.
- Fine-tuned faultloc: the same rule, on the mean over seeds. Clinic and text_bandit are read as controls.
- Three LLM seeds and exploratory logger choice carry no significance claim. Results are labelled descriptive.

Controls: `search` on `dpt` seed 0 (all three checkpoints) and `uniform` on `sft_infogain__s0-c1.00` must reproduce the
saved scores. The tolerance is 1e-3 per task. The notebook pins vLLM 0.32.0, which may differ from the version E2 first
ran on. If the LLM control fails, the shift is reported and LLM logger comparisons stay within the sweep.

## 2. Reference-prior sensitivity of the swap (W5)

The 2x2 swap on each E2 seed's offline and online picks, repeated with both Bayes oracles at the training prior
q = 0.05 (`--parts decomp_qtrain`). Candidates come from the same selection as `forks-e2`. This job reads `test_q50`.
Each access goes to the test ledger under `<candidate>/decomp_qtrain`. Output: `decomp_qtrain.csv.gz`, next to
`decomp.csv.gz`. Reported: does misused > missing still hold for the faultloc offline picks?

## 3. Executed successive halving (W6)

Successive halving at 10 % of the full online budget on the 12 checkpoints of fine-tuned faultloc, seed 0, validation
tasks, order seed 20261105. Every round starts a fresh process and vLLM engine for each survivor and plays only that
round's new tasks, with the selection stream `select/A`. The algorithm is `llm/sh_live.py`, tested equal to the replay's
`_pick_sh`.

Reported: live pick and path against replay on the saved losses, maximum and mean absolute per-task loss difference,
and measured load time, play time, wall clock and episodes. Load time counts as part of the cost.

## 4. If the budget ends early

The queue runs controls, Dark Room, fine-tuned LLM, swap, halving, in that order, by seed. Whatever finished is reported
with the unfinished part named. Selection-group results are computed only for groups with all candidates scored.
