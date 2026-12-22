# Preregistration: offline versus online ranking of research agents on DiscoveryWorld

Status: **draft until `LOCK.json` (same folder) records this file's SHA-256 and is committed.** The lock happens after
the pilot and before any validation or test episode. Changes after the lock go to `DEVIATIONS.md` in this folder, with
the date and the reason. Written 2026-11-10, revised 2026-11-14 before any model ran, and revised again on 2026-11-14
after the pilot, before any validation or test episode (the revision log is at the end).

## 1. Question

Multi-step agents, meaning a model and a harness, act in DiscoveryWorld, a simulated environment for automated
scientific discovery. Does a supplied-history (offline) score rank these agents the same way as their own full runs
(online)? The supplied histories are mainly other agents' recorded runs on the same tasks, the setting of offline
evaluation from deployment logs. Does the answer depend on who collected the supplied history? Where the two disagree,
is the online failure missing evidence (the agent did not collect what identifies the answer) or misread evidence? Does
a model read its own model's runs better than other models' runs?

## 2. Benchmark and tasks

DiscoveryWorld (`allenai/discoveryworld`, Apache 2.0) at commit `fd591323920be0d3786ef350955de1945aa571e5`, Easy
difficulty. Scenarios and scorers are unmodified. The harness skips only the API's PNG rendering and calls the same UI
JSON renderer. The lock check and every run record the commit of the checkout.

Four themes end in one categorical decision that the scenario knows, so no LLM judge is used: Proteomics (which species
is the outlier), Archaeology Dating (which artifact is oldest), Space Sick (which mushroom is contaminated) and Plant
Nutrients (which nutrient plants need). Combinatorial Chemistry, Reactor Lab, Lost in Translation and Rocket Science are
excluded before any data, because their ending is not one categorical decision read from measurements.

`manifests/discoveryworld/manifest.json` lists the seeds: pilot from 9000, validation from 1000, test from 2000. The
benchmark vets only seeds 0 to 4, so a seed enters only if it passes five gates, none of which looks at a model:

1. The scenario has exactly one correct option.
2. Every scripted logger runs without an error.
3. Every action of the expert logger succeeds.
4. The reference reader recovers the answer from the expert history (Section 9).
5. The reference solution reaches task success through this harness (Section 9).

All 580 scanned seeds passed, so each split holds the first 40 seeds per theme. The first `n_tasks` seeds per theme and
split are used. `n_tasks` is set at the lock by Section 8. Each online run has at most 100 steps, the benchmark's limit
for Easy tasks.

## 3. Candidates

Twelve candidates: four models crossed with three harnesses. Hub revisions are pinned in
`configs/llm/zoo/lean.revisions.json`.

| Name | Hub id | Revision | Size | Weights as served | Licence |
|---|---|---|---|---|---|
| `phi4` | `microsoft/phi-4` | `2db69c1c3e91` | 14B | FP8, quantised at load | MIT |
| `gemma3-12b` | `google/gemma-3-12b-it` | `96b6f1eccf38` | 12B | FP8, quantised at load | Gemma Terms of Use |
| `qwen3-14b` | `Qwen/Qwen3-14B` | `40c069824f42` | 14B | FP8, quantised at load | Apache 2.0 |
| `qwen3-32b-fp8` | `Qwen/Qwen3-32B-FP8` | `aa55da1ecc13` | 32B | FP8 checkpoint | Apache 2.0 |

Harnesses, defined in `src/icrl_misrank/dw/agent.py`:

- `react`: the last 8 steps, one short thought, then one action.
- `notes`: the last 4 steps and running notes the agent rewrites each step.
- `plan`: the last 8 steps and a plan rewritten every 15 steps.

Served by vLLM 0.32.0 (`configs/discoveryworld/requirements-vllm.txt`) with a 16,384-token context, the largest that
every model accepts. Temperature 0, seed 0, thinking off for Qwen3. Token limits per call: 220 (`react`, `plan`), 360
(`notes`), 200 for a plan, 512 for an offline answer. A reply that is not valid JSON gets one retry, then wastes the
step. A uuid or option number written as text counts as the number. Gemma, which has no system role, gets the system
text at the start of the user message. Every candidate gets the same prompts, limits and retries. An offline question
uses the pilot's wording of the `plan` style ("follow your written plan, and update it when the evidence changes"),
because there the plan is written in the reply. Online, the plan is rewritten every 15 steps and not in the reply.

## 4. Online and offline scores

**Online.** The agent acts until the task completes or 100 steps pass. Two outcomes are recorded: `success`
(the benchmark's task completion) and `progress` (its normalised procedural score). The primary online loss is one minus
the outcome fixed at the lock (Section 8). The other outcome is the secondary outcome. No knowledge score is used,
because it needs an LLM judge.

**Offline.** The candidate receives a recorded history, with the same harness style, and answers the task's decision
as a multiple-choice question. It takes no action. The option order is a fixed shuffle per task, the same for every
candidate and history. The last `Answer: <letter>` of the reply counts. If the reply names its choice instead, it counts
only when exactly one option is named. Any other reply is unparsed, and offline loss is 1 for a wrong or unparsed
answer. Seven histories, in two families and a floor:

| History | Family | Who collects it |
|---|---|---|
| `xp_phi4`, `xp_gemma3-12b`, `xp_qwen3-14b`, `xp_qwen3-32b-fp8` | cross-play (confirmatory) | That model's own online `plan` run on the same task, in this study |
| `expert` | control | Script that picks up the right instrument and measures every option |
| `expert_noisy` | control | The expert's measurements in a shuffled order, each after three random exploration steps |
| `none` | floor | Empty history |

**Cross-play.** Every candidate answers from every model's `plan` run, its own model's included, so all twelve
candidates face the same four sets of histories. The `plan` harness is used because its pilot runs identified the
answer most often (half the tasks for both pilot models, against 5 to 25% for `react` and `notes`), so its histories
range from sufficient to empty. This choice reads the evidence rate only, never a score. For the candidate `m|plan`, the
history `xp_m` is its own online run.

**`expert_noisy`.** The random steps are drawn from actions that cannot undo a measurement (moves, rotations,
teleports, reading, opening, activating, the discovery feed, and using the held instrument on a random object). Its
random stream is redrawn until the reference reader recovers the answer, so every `expert_noisy` history is sufficient.
On all 340 manifest tasks the first draw was sufficient, no history was shortened (at most 6,200 characters), and none
completed the task. It asks whether the candidates can find complete evidence in a messy log. The Easy scenarios hold
almost no natural decoys, so this control adds length and irrelevant readings, not misleading evidence.

Two rules apply to every history. First, a history ends before the step that completes the task, so it never contains
a final decision. The scripted loggers never decide. An agent's run can, and its choice would otherwise be an answer to
copy. An agent's thoughts are never shown, only its actions and their results.
Second, a history longer than 24,000 characters keeps its latest steps. The limit is in characters, so it is the same
for every tokenizer, and it keeps every prompt inside the context. Shortened histories are counted and reported.

## 5. Estimands

Selection is pooled over the four themes. For each logger, the offline pick minimises mean offline loss on validation
tasks. The online pick minimises mean online loss on validation tasks. Candidates that tie exactly share the pick: the
selector chooses among them with equal probability, so its loss on a task is the mean over the tied set. No pick depends
on candidate names.

**Excess** is the paired test-task difference in online loss, offline pick minus online pick. Intervals are 95%
percentile intervals from a task bootstrap stratified by theme (10,000 resamples). The p-value is the share of resampled
means at or below zero. **Regret** compares a pick with the best test candidate. That candidate is chosen on the test
tasks, so regret is optimistic for it and is descriptive. Validity is Kendall tau-b between mean offline loss and mean
online test loss across the candidates. Reliability is the Spearman-Brown split-half reliability of a score's candidate
ranking: the rank correlation between the candidate means of two halves, stratified by theme, averaged over 200 random
splits and then corrected. A negative estimate is reported as 0. Both carry task-bootstrap intervals. Reliability is reported for the offline scores and for
the online score, so that a low tau cannot be blamed on a noisy criterion without evidence.

**Own-history advantage.** For the cross-play history of model m: the offline accuracy of m's three candidates on it
minus their accuracy on the other cross-play histories, minus the same difference for the other nine candidates, whose
baseline also leaves out their own model's history. The difficulty of a history and each model's general reading skill
cancel. It is averaged over the four models per task, with a task-bootstrap interval stratified by theme.

## 6. Hypotheses and readings

- **H1, primary.** For each cross-play history, excess exceeds 0 (one-sided, Holm over the four cross-play histories,
  alpha 0.05). The practical threshold is 0.10. The four readings are exclusive and cover every case:
  1. *established failure*: the corrected test passes and the interval lies above 0.10.
  2. *bounded null*: the interval lies below 0.10.
  3. *suggestive*: the estimate exceeds 0.10 and reading 1 does not hold.
  4. *inconclusive*: anything else.
  Each of the four gets its own label. The study reports offline evaluation from deployment logs as misranking these
  agents if at least one cross-play history is an *established failure* and informative (below).
- **H2, logger dependence.** The controls `expert` and `expert_noisy` get the same test and readings, with Holm over
  their two members. If excess is at least 0.10 under one history and below 0.10 under another, the failure depends on
  the supplied-history distribution.
- **H3, reliability is not validity.** Report reliability and tau together per history, with intervals. No threshold is
  claimed.
- **H4, history disagreement.** Report whether the six offline picks differ. There is one selection group, so this is
  descriptive and gives no false-alarm rate.
- **H5, online check.** Replay successive halving at 10% and 25% of validation evaluations, 200 task orders, and report
  test regret against the offline picks. Replay does not time model loads. It is labelled replayed.
- **H6, mechanism (descriptive).** For each logger, the paired test-task difference between the offline pick and the
  online pick in three rates: the agent's own measurements identify the answer (reference reader, Section 9), the task
  is completed, and the expert history is read correctly. The paper's account predicts that an offline pick with
  positive excess collects sufficient evidence less often and reads supplied evidence at least as well.
- **H7, own history (descriptive).** The own-history advantage of Section 5, pooled and per model, with intervals.

**Directional predictions**, written before any validation or test episode from the earlier studies of this project
(the LLM text-task study, the BoxingGym study and the logger sweep). Each is read on test data from its 95% interval:
*confirmed* if it lies above 0, *refuted* if below, *not confirmed* otherwise. None changes the label of H1.

- **P1.** At least two of the four cross-play histories are informative on validation (the permutation test below).
  Earlier studies found offline scores reliable, so realistic histories with graded evidence should separate candidates.
- **P2.** Offline accuracy rises with the evidence in the history: cross-play (mean of the four) above `none`,
  `expert_noisy` above cross-play, and `expert` above `expert_noisy`. Three intervals, one per step.
- **P3.** On cross-play histories whose own run identified the answer (reference reader), accuracy is below accuracy on
  `expert` histories. Earlier studies found that agents misread supplied evidence more often than they lack it, so a
  sufficient but realistic history should still be read worse than a clean one.
- **P4.** The own-history advantage (H7) is above 0. In BoxingGym, models read their own histories better than supplied
  ones.

**Eligibility.** The ranking is testable only if the candidates differ online. On validation, the range of mean online
loss across candidates must be at least 0.10, and a permutation test of that range (candidate labels shuffled within
each task, 2,000 permutations) must give p below 0.05. The test is needed because twelve equal candidates show a raw
range above 0.10 by chance in most simulated studies at these task counts (`docs/21_discoveryworld_review.md`). If the primary outcome is not eligible, H1 reads *inconclusive (not
eligible)*.

**Informative offline score.** The same permutation test is applied to each history's offline loss on validation. If
it does not reject, that offline score does not separate the candidates. A positive excess under that history is then
read as "this offline score cannot rank these agents", not as "it ranks them in the wrong order". A misranking claim
needs an informative offline score. The label of H1 is reported either way.

**Evidence.** One model and harness pool at Easy difficulty: an existence test, not a prevalence estimate. Section 12
states what the task counts can detect.

## 7. Order and blinding

1. Pilot on its own seeds (`queues/dw_pilot.yaml`), on the GPU type of the main run, then the checks of Section 8
   (`queues/dw_pilot_check.yaml`, `queues/dw_pilot_xp.yaml`).
2. Lock (Section 8), commit.
3. Main run (`queues/dw_main.yaml`): lock and benchmark-commit check, scripted histories, then every model's online pass
   on validation and test, then every model's offline pass, which needs all four online passes for the cross-play
   histories. Both passes include the replicate tasks of Section 9. Status output shows only episode counts.
4. Freeze: `python -m icrl_misrank.dw.analysis freeze` reads validation only and writes `picks.json`, committed as
   `protocol/discoveryworld/picks.json` **before any test statistic is computed**. It fixes the picks under both
   outcomes, eligibility and whether each offline score is informative. It refuses incomplete data.
5. `python -m icrl_misrank.dw.analysis test` refuses picks that are not committed, then computes the test statistics
   once.

Test episodes exist on disk before the freeze, because each model is loaded once per pass. Blinding is by analysis: no
code path reads a test score before the picks are committed. The offline pass reads test online runs only as histories
to show, never their scores.

## 8. Fixed at the lock, from the pilot only

The pilot runs `phi4` and `qwen3-32b-fp8` with all three harnesses on the five pilot tasks of every theme (60 online
runs per model). `python -m icrl_misrank.dw.analysis pilot` prints the values below and the lock command. The lock
records them with the pool, and pins the harness, the analysis, the manifest, the serving code, the model list and both
requirement files.

- **Primary outcome.** `success` if mean pilot success across models is at least 0.05 and the spread between models is at
  least 0.15. Otherwise `progress`. The rule only orders the two outcomes, and it is noisy at pilot size. Both outcomes
  are always reported (Section 11).
- **`n_tasks`.** The largest of 15, 20, 25, 30, 35, 40 whose predicted main-run time is at most 11 GPU-hours, at the
  slowest pilot model's calls per second. The prediction counts online runs, offline questions (seven histories), the
  replicate pass and two model loads per model.
- **Pool.** All three harnesses. If no task count fits, the `plan` harness is dropped, because it is the closest to
  `react`, and the task count is chosen again for the eight remaining candidates. If none fits then either, the study
  is not locked.

The pilot may also fix bugs in the harness and prompts. Any such change happens before the lock. Pilot seeds are never
reused.

## 9. Controls

No control involves a candidate model.

- **Online positive control.** The reference solution measures every option and then makes the correct decision. It
  must reach task success on every task (manifest gate 5). This shows that success can be registered through this
  harness on every task, including seeds the benchmark did not vet.
- **Offline positive control.** The reference reader applies one fixed rule per theme to a record
  (`src/icrl_misrank/dw/controls.py`): the species whose protein values lie farthest from its nearest neighbour, the
  single oldest dated artifact, the mushroom with a contamination reading, the only nutrient found in two plots. It must
  recover the answer from every expert history (manifest gate 4). An expert history is therefore sufficient.
- **Offline floors.** Accuracy on the `none` history is compared with chance (the mean of one over the number of
  options, 0.30 pooled). The reference reader must recover the answer from every `expert_noisy` history (by
  construction, Section 4), and is applied to every cross-play history to report how often it is sufficient.
- **Instrument table.** For each history and theme: the share of histories whose measurements identify the answer, the
  share of options measured, and the number of steps shown.
- **Run-to-run change.** Every candidate repeats the first three validation tasks of each theme, online and offline.
  The share of repeated episodes whose result changes is reported. Decoding is greedy, but batched serving is not
  bit-reproducible. Test tasks are never repeated.

## 10. Missing data, failures and exclusions

- The analysis runs on complete data only. Freeze and test list every missing episode and stop. No task or candidate is
  dropped silently, and none is dropped after the lock.
- A failed episode is logged in `errors.jsonl` and reruns when the queue is resumed. An episode that still fails after
  three reruns is recorded in `DEVIATIONS.md` with its error and scored as a failure for that candidate (online loss 1,
  offline answer wrong).
- An invalid reply wastes its step, after one retry. A simulator error also wastes the step and is counted. An unparsed
  offline answer is wrong. A reply cut at the token limit is counted.
- These rates are reported per candidate: invalid steps, retries, cut-off replies, simulator errors, unparsed offline
  answers and shortened histories. They are part of each score and are not corrected for.

## 11. Secondary and sensitivity analyses

None of these changes the label of H1. Each is reported whatever it shows.

- **Secondary outcome.** The outcome that is not primary, with its own online pick frozen from validation, the same
  offline picks, the same test and the same readings.
- **By theme.** Excess per theme with intervals, to show whether one theme carries the pooled result.
- **Procedure level.** The primary interval is conditional on the frozen picks. A joint bootstrap (2,000 draws) redraws
  validation tasks, lets both selectors pick again, and redraws test tasks. It reports the excess of the whole procedure
  and how often each candidate is picked.
- **Adaptive replay** (H5), **mechanism** (H6), **own history** (H7), the predictions P1 to P4, **regret**, and the
  per-candidate table: both online outcomes with intervals, completion, sufficient evidence, coverage, steps, tokens and
  offline accuracy per history.

## 12. Power

Standard error of the paired excess, and the smallest true excess with 80% power, by task count. Discordance is the
share of test tasks on which the two picks differ in outcome. It bounds the variance of a paired difference of binary
losses, so the numbers are conservative. "Test" is the one-sided test at the first Holm step (alpha 0.05 over the four
cross-play histories). "Established" also needs the interval to clear 0.10. `python -m icrl_misrank.dw.analysis power`
prints the full table.

| Tasks per theme | Test tasks | SE at discordance 0.4 | Smallest excess, test (0.2 / 0.4 / 0.6) | Smallest excess, established (0.2 / 0.4 / 0.6) |
|---|---|---|---|---|
| 15 | 60 | 0.082 | 0.18 / 0.25 / 0.31 | 0.26 / 0.33 / 0.38 |
| 20 | 80 | 0.071 | 0.15 / 0.22 / 0.27 | 0.24 / 0.30 / 0.34 |
| 25 | 100 | 0.063 | 0.14 / 0.19 / 0.24 | 0.23 / 0.28 / 0.32 |
| 30 | 120 | 0.058 | 0.13 / 0.18 / 0.22 | 0.21 / 0.26 / 0.30 |
| 35 | 140 | 0.053 | 0.12 / 0.16 / 0.20 | 0.21 / 0.25 / 0.28 |
| 40 | 160 | 0.050 | 0.11 / 0.15 / 0.19 | 0.20 / 0.24 / 0.27 |

The design can establish only a large failure, an excess of about 0.2 to 0.4 in loss. Smaller effects stay suggestive or
inconclusive. A bounded null needs an estimate near zero with a small standard error, which happens mainly when both
selectors pick the same candidate.

**Simulated error rates of the whole rule.** `scripts/dw_operating_characteristics.py` simulates studies with twelve
candidates and applies eligibility, the bootstrap, Holm over four histories and the readings to one history; the rates
hold for each cross-play history. Online losses are evenly spaced from 0.3 to 0.7, except in the first scenario. Each
row is 300 simulated studies (seed 20261114).

| Scenario | Tasks per theme | Eligible | Offline score informative | Established failure | Suggestive | Bounded null | Inconclusive |
|---|---|---|---|---|---|---|---|
| No online differences | 20 | 0.04 | 0.03 | 0.00 | 0.01 | 0.01 | 0.98 |
| No online differences | 40 | 0.04 | 0.04 | 0.00 | 0.00 | 0.03 | 0.97 |
| Offline ranks like online | 20 | 1.00 | 1.00 | 0.00 | 0.05 | 0.68 | 0.27 |
| Offline ranks like online | 40 | 1.00 | 1.00 | 0.00 | 0.01 | 0.88 | 0.11 |
| Offline ranks opposite to online (true excess 0.37) | 20 | 1.00 | 1.00 | 0.96 | 0.04 | 0.00 | 0.00 |
| Offline ranks opposite to online (true excess 0.37) | 40 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| Offline at ceiling for all (true excess 0.18) | 20 | 1.00 | 0.03 | 0.37 | 0.34 | 0.08 | 0.21 |
| Offline at ceiling for all (true excess 0.18) | 40 | 1.00 | 0.04 | 0.47 | 0.23 | 0.14 | 0.16 |

Three points follow. The eligibility test holds its 5% level, and a false *established failure* occurred in at most one
of 300 studies when the offline score ranks like the online score or when no candidate differs. A true reversal of this
size is established almost always. An offline score at ceiling yields *established failure* in about four of ten studies: the excess is
real, because such a score picks at random, but it is not a wrong ranking. The informative-score check flags these
cases in about 96 of 100 studies, which is why Section 6 fixes that reading in advance.

## 13. Threats to validity

- **Online success mixes three skills.** Collecting evidence, reading it, and executing the final action. Two execution
  details of the unmodified scenarios add noise that is not about evidence. In Proteomics the named teleport locations
  do not match the statues beside them, and the flag must lie on one exact square. In Archaeology Dating the task text
  says "one square right/to the west", and the scorer wants one square east. H6 separates collection from the rest.
- **Guessing.** A decision made without evidence succeeds with probability one third (one fifth in Plant Nutrients),
  0.30 pooled. `success` therefore has a floor, and an agent that guesses can beat one that measures and runs out of
  steps. `progress` credits collection steps, but its scale differs by theme: the Space Sick scorecard credits trying
  all five instruments, so the reference solution succeeds with progress 0.5.
- **Easy offline question.** An expert history states the answer almost directly in Space Sick and needs one comparison
  in the other themes. In Plant Nutrients the needed nutrient is also the only one in two plots, so counting plots
  answers the question without reasoning about plants. Offline accuracy may sit near the ceiling for every candidate.
  Section 6 fixes how an uninformative offline score is read.
- **Histories from other agents.** A history is cut before the completing step, but earlier steps can still hint at an
  intention, such as picking up one mushroom.
- **Pool-dependent histories.** The cross-play histories come from this pool's own runs, so a different pool gives
  different histories. That is the deployment setting the study is about, and it is stated with every result. For the
  three `plan` candidates, one history is their own run, which H7 separates from the other own-model histories.
- **Artificial noise.** `expert_noisy` adds random exploration steps, not the misleading evidence a real log can hold.
  It is a control for length and irrelevant readings only.
- **Correlated candidates.** The twelve candidates are four models with three harnesses each. Tau treats them as twelve
  points, so its interval covers task sampling only.
- **One run per episode.** Greedy decoding with batched serving. The replicate pass measures the change between two
  runs. It does not replace repeated runs of every episode.
- **Scope.** Easy difficulty, four of eight themes, open models up to 32B served with FP8 weights, text observations,
  teleport actions available, one family of prompt harnesses, English.
- **Selection on a noisy pilot.** The outcome rule and the task count come from 60 pilot runs per model.
- **Fixed answer cycle.** In three themes the correct option is a fixed function of the seed, so consecutive seeds
  balance the answers. An agent sees one task at a time and cannot use this.

## 14. Reporting

Reported whatever the result: every row of `test_results.csv` (per logger: picks, excess with interval, both p-values,
label, regret, tau and reliability with intervals, whether the offline score is informative), `test_secondary.csv`,
`test_by_theme.csv`, `candidates.csv`, `instruments.csv`, `compute.csv` and `test_summary.json`, which also holds the
procedure-level estimates, H5, H6, H7, the predictions, the floors, the failure rates and the run-to-run change.

- **Compute.** GPU type, vLLM version, GPU-hours per model including model loads, calls and tokens (`compute.csv`,
  `timing.jsonl`), and the pilot's cost.
- **Provenance.** Each model folder holds `run_meta.jsonl`: time, arguments, package versions, benchmark commit,
  repository commit, and the digests of the manifest and the lock.
- **Release.** Per-episode records with every step and reply, the scripted histories, the manifest, the lock, the frozen
  picks and the analysis code. Every table rebuilds from the records on a CPU.
- **Assets.** DiscoveryWorld is Apache 2.0. Model licences are in Section 3. No human subjects and no personal data.

## Revision log (before the lock)

2026-11-14, after a review of the 2026-11-10 draft and before any model ran:

- Supplied histories end before the completing step. In a check of the draft's loggers, the random logger completed 11 of
  340 tasks, and its choice was in the history.
- Manifest gates 4 and 5 added. The task lists did not change: all 580 scanned seeds pass.
- Exact ties share the pick. The draft broke ties by candidate name.
- Eligibility uses a permutation test. The draft's raw range passes by chance for twelve equal candidates.
- The readings are exclusive and cover every case. The reading of an uninformative offline score is fixed.
- Added: the secondary outcome, theme-level and procedure-level estimates, H6, intervals for tau and reliability, online
  reliability, the replicate pass, completeness checks, the failure rule, and the power table.
- Answer parsing takes the last answer line and accepts an unambiguously named option. Offline answers get 512 tokens.
- Context 16,384 tokens and a 24,000-character history limit, so a long history cannot overflow the context.
- Bootstrap resamples raised from 2,000 to 10,000. The pilot uses all five pilot tasks per theme.
- The pool reduction for an over-budget pilot is fixed in advance. The lock pins the serving code, model revisions and
  both requirement files, and the benchmark commit is checked.

2026-11-14, after the pilot and before the lock (Section 8 allows prompt fixes here):

- The `plan` instruction said "update it when the evidence changes", but a plan is only rewritten every 15 steps and the
  action reply has no plan field. phi4 answered by writing an updated plan as prose before the JSON action; 99.9% of its
  769 invalid pilot steps (38 per episode, 0 to 88) were such replies cut off at 220 tokens. The instruction now says the
  plan is rewritten every 15 steps and is not to be rewritten in the reply. The change was made for the reply format,
  not for a score. phi4 with `plan` reran on the pilot tasks (`queues/dw_pilot_check.yaml`), which never enter
  validation or test, and `gemma3-12b` and `qwen3-14b`, which the pilot did not load, ran one task per theme as a crash
  and format check.
- Result of the check: phi4 with `plan` had 0 invalid steps per episode (38.45 before), 0.75 retries (75.9) and 107.8
  calls (182.9); its remaining 7 cut-off replies per episode are the plan calls at their 200-token limit, whose text is
  still used. `gemma3-12b` and `qwen3-14b` ran without an error, with at most 2.5 invalid steps per episode.
- The task count is recomputed with the pilot report's rule, unchanged, after phi4's `plan` pilot episodes are replaced
  by their rerun (`scripts/dw_replan.py`; no score is read): 100.5 calls per online episode instead of 113, at the
  same 6.59 calls/s, so n = 20 fits the 11 GPU-h budget (10.4 GPU-h) where the broken prompt gave n = 15. The lock uses
  n = 20, which is also a task count that Section 12 simulates. The primary outcome stays `progress`: the rerun had no
  success either, so the outcome rule still reads mean success 0.033 and spread 0.067.

2026-11-14, cross-play redesign, before any validation or test episode. Lock v1 (commit 7cb5807, protocol digest
29c49306) is withdrawn. No main-run episode had run: the run root holds only `pilot`, `pilot_check` and the monitor.

- Reason: the pilot showed that the scripted offline histories cannot rank by construction. The reference reader found
  the answer in 100% of `expert` histories, 5% of `partial` and 0% of `random`. Offline accuracy was 0.95 to 1.0 on
  `expert` and near chance on the other two, for every pilot candidate. The informative-score check of Section 6 would
  then read most offline scores as "cannot rank", and Section 12 shows a ceiling score passes that check in about 3% of
  studies.
- The confirmatory offline family is now cross-play: each model's online `plan` run on the same task, shown to every
  candidate. `plan` is chosen from the pilot's evidence rates only (0.5 for both models, against 0.05 to 0.25 for the
  other harnesses). `partial`, `random` and the logger model `qwen3-4b` are dropped. `expert` stays, and `expert_noisy`
  is added as a control (Section 4). Holm runs within each family.
- Added: the own-history estimand (Section 5), H7, and the directional predictions P1 to P4 (Section 6).
- The main run is now an online pass for every model, then an offline pass. The task-count rule counts seven offline
  histories and two loads per model. Recomputed with `scripts/dw_replan.py` (no score read): 10.1 GPU-hours at n = 20,
  10.4 under the withdrawn design, so n = 20 stands. The primary outcome stays `progress`.
- An offline question uses the pilot's wording of the `plan` style. The online wording of the earlier fix ("do not
  rewrite it in your reply") would contradict the offline plan prompt.
- Manifest gate 2 was rechecked with the new scripted loggers: all 340 tasks of the manifest pass, so the task lists do
  not change.
- `queues/dw_pilot_xp.yaml` asks the two pilot models the new offline questions on the pilot tasks before the lock. It
  checks format and length, and whether scores sit at chance or at the ceiling. It runs no online episode and reads no
  validation or test task.
- Result of `queues/dw_pilot_xp.yaml` (600 offline questions, commit 66a9d0d). Cross-play accuracy was 0.56 (`xp_phi4`)
  and 0.59 (`xp_qwen3-32b-fp8`), between `none` (0.23, chance 0.30) and `expert` (0.96). It was 0.81 on cross-play
  histories whose run identified the answer and 0.34 on the rest. `expert_noisy` was 0.88. With six candidates and 20
  tasks, the permutation test separated the candidates under `xp_phi4` (p 0.028) and `expert_noisy` (p 0.012), not under
  `xp_qwen3-32b-fp8` (p 0.88) or `expert` (p 0.88). No history was shortened, including 100-step runs. 29 of 600 answers
  were unparsed, most of them replies that declined to choose; 5 stopped at the token limit.
- The answer parser now accepts an opening bracket after the letter ("Answer: B (vortisquid)"), as the rule in Section 4
  says. Over the 1,080 offline replies of the pilot and this check, 5 unparsed replies become parsed and no parsed answer
  changes.

