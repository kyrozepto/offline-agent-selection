# Preregistration v3-zoo: offline vs online ranking of frozen chat models on BoxingGym

Status: **locked when `ZOO_LOCK.json` (same folder) records this file's SHA-256 and is committed**, before any
validation or test task of this study runs. Changes after the lock go to `DEVIATIONS.md` in this folder, with the
date and the reason. Written 2026-10-23.

Scope. This is the frozen-model (zoo) part of the v3 draft (`PROTOCOL_DRAFT.md`). It runs on the remaining
Colab G4 quota (about 6 GPU-h). The fine-tuned pool F, the shifted test split, the Bayes designer and the API
frontier model are not part of this lock. The controlled LoRA screen (`SCREEN_8H_PROTOCOL.md`) and the larger
controlled design (`CONTROLLED_PROTOCOL.md`) stay deferred and separate. Nothing in this file pools with them.

Everything not restated here follows `PROTOCOL_DRAFT.md` Sections 1 and 2 (environments, episode protocol, the
eight documented harness changes, the four modes, the exact decision swap). The code is the `lean` branch at the
lock commit. BoxingGym is pinned at `b43e38cb03d09c13efa9cf4d9bae740d51157bfd`.

## 1. Question

Does a supplied-evidence score (offline: answer from random-logger experiments) rank frozen LLM agents the same
way as their own experimentation (online: design ten experiments, then answer)? Where it does not, is the online
failure misread evidence (the agent reads its own data worse than a Bayes reader) or missing evidence (its designs
are worth less than random ones to a Bayes reader)?

## 2. Environments

- Confirmatory candidates, subject to eligibility (Section 6): death process (query time shown), dugongs,
  peregrines, IRT, hyperbolic temporal discounting.
- Descriptive only: location finding (approximate swap, docs/16).
- Excluded: survival (outcome-balanced evaluation set makes the Bayes rule score chance, docs/16 item 11),
  emotion, moral machines, Lotka-Volterra (draft Section 1).

Goal `direct`, prior included, `T = 10` experiments, 10 evaluation questions, temperature 0, 512 completion tokens
per turn, thinking off for Qwen3.

## 3. Tasks and splits

- Validation: seeds 1000 to 1029 (30 tasks per environment).
- Test: seeds 2000 to 2029 (30 tasks per environment).
- Modes per task: online, offline, shuffled, zero.

Both splits run in one server session per model (validation first). Test files are written to Drive during the
run but **no test statistic is computed or looked at until `eligibility.json` (Section 6) is computed from
validation only and committed**. The only test-split quantity read before that commit is the episode count per
candidate (completeness).

## 4. Primary error metric

Per task `t`, mode `m`, candidate `c`, with `E` the mean per-question error over the task's 10 questions:

- Squared-error goals (death process, dugongs, peregrines, location finding):
  `e = log(E_agent + eps) - log(E_swap,logger + eps)`.
- 0/1 goals (IRT, hyperbolic): `e = E_agent - E_swap,logger` (error rates).

`E_swap,logger` is the swap's error on the same task's random-logger data (the offline data state, identical for all
candidates). So `e = 0` means the agent matches a Bayes reader of random data, and `e` differences between
candidates on the same task are log error ratios (or error-rate differences).

**Unparsed answers.** A question whose answer does not parse is scored with the error of the swap's zero-data
(prior) answer to that question, the error of an answer that uses no information.

**eps** = 1% of the median, over the 5 pilot tasks, of the per-task mean zero-data swap error
(`scripts/boxing_metric_constants.py runs/boxing/pilot`):

| Environment | median zero-data swap MSE | eps |
|---|---|---|
| death process | 286.1 | 2.861 |
| dugongs | 0.33907 | 0.0033907 |
| peregrines | 1523.4 | 15.234 |
| location finding | 44.176 | 0.44176 |

The death-process pilot swap had the query time hidden. eps only bounds the log near zero, so this is kept.

**Decomposition** (exact on the log scale, squared-error goals, analogous differences on 0/1 goals):

- `misread_online = log(E_agent,online + eps) - log(E_swap,own + eps)` (swap on the agent's own online data)
- `missing = log(E_swap,own + eps) - log(E_swap,logger + eps)`
- `e_online = misread_online + missing`
- `misread_offline = e_offline` (the swap on logger data is the reference)
- `D = e_online - e_offline` (collection deficit), `U = e_offline` (use error)

Secondary metrics: raw mean and median errors, BoxingGym's standardised error, Brier score on 0/1 goals.

## 5. Candidates and the format gate

Fixed run order (the queue `queues/boxing_zoo.yaml` runs it top to bottom). Hub revisions are the v2 pins in
`configs/llm/zoo/lean.revisions.json`:

1. qwen3-8b
2. llama3.1-8b
3. qwen3-14b (FP8 weights on the fly)
4. qwen3-32b-fp8
5. gemma3-12b (FP8 on the fly)
6. phi4 (FP8 on the fly)
7. olmo3-7b-instruct
8. qwen3-4b
9. gemma3-4b
10. llama3.2-3b
11. olmo3-7b-sft
12. olmo3-7b-dpo

qwen3-0.6b and qwen3-1.7b are not run (they failed the format check in the pilot).

**Budget stop.** If the GPU quota ends before the list does, the candidate set is every candidate whose validation
and test episodes are complete. Because the order is fixed here, the set does not depend on results. A candidate cut
off mid-run is excluded and listed.

**Format gate** (on validation, before its test split runs, `run.py --format-gate 0.9`): pooled over all online
validation episodes of the six environments, the valid-reply rate, the valid-design rate and the answer-parse rate
must each be at least 0.90. A failing candidate does not run the test split and is excluded from every analysis.
Additionally, a candidate enters an environment's analysis only if its online valid-design rate and its parse rate
(online and offline) in that environment's validation episodes are at least 0.90.

## 6. Eligibility (validation only)

Computed by `src/icrl_misrank/boxing/analysis.py` from validation episodes and their swap, written to
`runs/boxing/zoo/eligibility.json` and committed before any test statistic. An environment is eligible for Z1 to Z3
if all hold:

1. **At least 3 candidates** pass the format rules in that environment.
2. **Use floor:** for the best candidate (highest use), `use = 1 - mean_t e_offline / mean_t e_zero >= 0.25`
   (on the primary scale the swap on logger data is 0, so this is the share of the zero-data excess removed by
   supplied data). Undefined if `mean_t e_zero <= 0`, then not met.
3. **Bayes-gain floor:** `mean_t E_swap,logger <= 0.8 * mean_t E_swap,zero` (raw scale).

Location finding is never eligible for confirmatory statements.

## 7. Selectors (validation)

- **S1 offline:** the candidate with the lowest mean validation `e_offline`.
- **Online:** the candidate with the lowest mean validation `e_online` (full online validation).
- Ties (equal to 1e-12): smaller model, then name.
- Secondary: uniform online, successive halving and LUCB at 10%, 25%, 50% of the full online validation budget,
  the procedures of `paper/workshop/scripts/analyze_instrument.py` (A4), over the validation task x candidate
  matrix of `e_online`, 1,000 random task orders, seed 0.

## 8. Outcomes and tests (test split)

- **Z1 selection excess (primary).** Per eligible environment:
  `excess = mean_t e_online(S1 pick) - mean_t e_online(online pick)` on test tasks. Practical threshold 0.10.
  One-sided paired t test over the 30 test tasks (H0: excess <= 0), Holm over eligible environments at 0.05, and a
  95% paired bootstrap interval (10,000 resamples, seed 0). Also reported: a bootstrap that resamples validation
  tasks too and redoes both selections (selection uncertainty). If both selectors pick the same candidate, the
  excess is 0 by construction and reported as agreement.
  *Prediction stated in advance (B1, from the v2 zoo):* excess below 0.10 in every eligible environment. The pilot
  (5 tasks, 2 models) showed an offline/online order flip in location finding and a 16x online gap against a 1.4x
  offline gap in peregrines, so a violation is plausible.
- **Z2 ranking agreement.** Kendall tau between the test mean `e_offline` order and the test mean `e_online` order
  over all included candidates, per environment, with a bootstrap interval over tasks. Also the rank correlation
  between validation S1 scores and test `e_online` (validity), and the split-half reliability of `e_offline`
  (reliability), as in paper Section 6.
- **Z3 covariance.** Cov(U, D) and `kappa = -Cov(U, D) / Var(U)` across candidates per environment (candidate means
  over test tasks). Prediction (v2 C1): `kappa > 1` exactly in the environments where Z1 exceeds 0.10.
- **B4.** Spearman correlation between `missing` and `D` across candidates, per environment.
- **B5 feedback sensitivity.** Per candidate and environment, paired over test tasks: `e_shuffled - e_offline`.
  Reported as the share of candidate-environment cells whose 95% t interval lies above 0.
- **B6 supplied vs own histories.** Per candidate and environment, paired over test tasks:
  `misread_offline - misread_online`. Reported as the share of cells whose 95% t interval lies above 0 and the
  sign of the mean.
- **Decomposition table.** Per environment and candidate: `e_offline`, `e_online`, `misread_online`, `missing`.

Z2, Z3, B4 to B6 and everything on location finding are descriptive (no multiplicity correction claimed).
Raw-scale versions of Z1 and Z2 (mean error, median error) are reported as sensitivity analyses.

## 9. Compute and cost reporting

One RTX PRO 6000 (96 GB) on Colab, about 6 GPU-h. Per candidate the run records server start-up and episode wall
time (`timing.jsonl`), prompt and completion tokens per episode. Selector costs are reported in GPU seconds and in
tokens. The swap runs on CPU after the GPU run (`scripts/boxing_swap.py`), outside the GPU budget.

## 10. What would change the conclusions

- No eligible environment: the study reports Z2, B5, B6 and the decomposition descriptively.
- Fewer than 3 included candidates overall: no selection statement, descriptive only.
- An infrastructure failure that loses episodes: the affected candidate-split is rerun (episodes resume), and if
  it cannot be, the candidate is excluded and listed. Episodes are never dropped selectively.
