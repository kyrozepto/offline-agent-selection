# Preregistration: prospective logger sweep and phase-diagram boundary (ICML plan A3 + C3, text pools)

Status: final (2026-11-16). Binding once `LOCK.json` in this folder records the SHA-256 of this
file, of `scripts/logger_prospective.py`, of `boundary.json` and of `predictions.csv`, and is committed. **The lock must
be committed before anyone reads a result from seeds s3 and later** (stage B of `protocol/icml/e2_ext/`): the stage-1
look, `e2_ext_eval` metrics, or the analysis folder `llm_analysis/e2_ext/`. Training curves are not results. Later
changes go to `DEVIATIONS.md` in this folder.

## 1. Why

The workshop logger sweep (`protocol/llm/LOGGER_SWEEP_PROTOCOL.md`) was post hoc: picks and test results were known
when the loggers were chosen. Reviewers read it as "the failure is logger-dependent, and we found that after the
fact." This study fixes, before any new data, (a) which logger and history-length cells fail on new seeds, (b) which
T1 term dominates the failures, and (c) a phase-diagram boundary fitted on the workshop groups only, then scores all
three out of sample on the new seeds.

## 2. What is unchanged

- Pool, recipes, checkpoints, environments, manifests, picks, estimand: `protocol/llm/` and `protocol/icml/e2_ext/`.
- Loggers, history lengths, curve weights and scores: exactly as in the workshop sweep. `uniform` (the paper's
  logger), `infogain` (`bayes_infogain_q0.5`), `greedy` (`bayes_greedy_q0.05_e0.2`), `mix`
  (`bayes_infogain_q0.5_e0.5`). History variants `curve` (the paper's offline selector, mean over lengths) and `full`
  (length T only).
- The T1 split (`paper/workshop/scripts/analyze_t1.py`): $D = D_{\text{info}} + D_{\text{read}}$ relative to the
  logger, with the exact posterior reader at $q = 0.5$ on validation tasks.
- Excess: test loss at $q = 0.5$ (`test_q50`) of the logger's pick minus the online pick's.

## 3. Units

A **group** is one fine-tuned seed in one environment under one logger and one history variant. Workshop: 3 seeds x 3
environments x 4 loggers x 2 variants = 72 groups (21 with excess >= 0.10). New, stage B: the same 72 cells for seeds
s3 to s5. If stage C of `e2_ext` runs, seeds s6 to s9 are scored with the same locked files, reported separately and
pooled.

A **cell** is (environment, logger, variant): 24 cells, each the mean over its seeds.

## 4. Locked predictions (A3)

Written to `predictions.csv` by `python scripts/logger_prospective.py fit` from the workshop seeds only.

- **P1, which cells fail.** A cell is predicted to fail if its workshop mean excess is >= 0.10. That gives 7 of 24
  cells: `faultloc` x {`uniform`, `greedy`} x {curve, full}, `clinic` x `greedy` x {curve, full}, and `text_bandit` x
  {`uniform`, `greedy`} x full. All `infogain` and `mix` cells are predicted not to fail.
- **P2, which T1 term dominates.** For each cell, the larger of the mean reading penalty and the mean information
  penalty over workshop groups whose offline pick differs from the online pick (`read`, `info`, or `none` when every
  pick matched). 16 of 24 cells predict `read`.

Scoring, on the new seeds:
- P1: number of cells where the predicted label matches the new-seed label (cell mean excess >= 0.10), against a
  permutation null that shuffles predictions across cells (10,000 permutations, one-sided). Also the Spearman
  correlation between workshop and new cell means.
- P2: over new groups whose offline pick differs from the online pick in cells that predict `read` or `info`, the
  number whose larger penalty matches. Reported as a count, no test (the groups share candidates).

## 5. Locked boundary (C3, text pools)

**Axes, fixed by T3 before plotting.** For each group, with candidates $i$ in the pool:
- $x = \mathrm{median}_i\, B_{\text{own},i} - B_{\text{logger}}$: the exact reader's loss on the pool's own histories
  less its loss on logger histories. Negative means the logger is less informative than the typical candidate.
  This is the Bayes-error form of the plan's entropy axis $H(\tau \mid h_{\text{pool}}) - H(\tau \mid h_\beta)$; it is on
  the loss scale of the outcome and is already on disk. The entropy form stays in the T2 bounds (C1).
- $y = \log(\mathrm{sd}_i D_{\text{info},i} / \mathrm{sd}_i U_i)$: collection spread relative to use spread. The log
  because it is a ratio of scales.

**Outcome.** fail = 1 if the group's excess is >= 0.10, the paper's threshold.

**Model.** Unpenalised logistic regression $\mathrm{logit}\,P(\text{fail}) = a + b x + c y$, maximum likelihood on the
72 workshop groups. No feature or model search: this is the only model fitted. Fitted values (`boundary.json`):

| | $a$ | $b$ (x) | $c$ (y) | in-sample AUC | leave-one-seed-out AUC |
|---|---|---|---|---|---|
| workshop fit | -1.463 | -6.69 | 0.483 | 0.79 | 0.68 |

The signs agree with T3: failure is more likely when the logger is less informative than the pool ($b < 0$) and when
collection varies more than use across candidates ($c > 0$). The leave-one-seed-out AUC is modest, so a weak
out-of-sample result is a live outcome and will be reported as such.

**Scoring on new groups (primary C3 result).**
- Primary set: all new groups (both history variants, 72 for stage B). Secondary: `curve` groups only.
- AUC of the locked predicted probabilities against the observed fail labels, with a 95% percentile interval from a
  cluster bootstrap over (environment, seed) clusters (10,000 resamples, seed 20261116). The loggers and variants of
  one seed share candidates, so they are not independent.
- **Supported** if the interval's lower end is above 0.5.
- Calibration: Brier score, mean predicted vs observed rate, calibration intercept and slope.

The features use validation data only; the outcome uses `test_q50`. The boundary can therefore be applied before test
data are opened, which is the "a priori" use the paper claims.

## 6. Data flow

1. `queues/icml_e2_ext_stage1.yaml` (running): trains s3 to s5 and evaluates the `uniform` logger.
2. `queues/icml_logger_prospective.yaml`: `check` first, then the sweep for loggers `infogain`, `greedy`, `mix` on the
   36 new checkpoints (validation only, no final split).
3. `analyze_t1.py` and `analyze_logger_sweep.py` with the new seeds included, written to a separate tables folder
   (Section 9).
4. `python scripts/logger_prospective.py score --tables <folder>`: refuses to run unless the lock checks.

## 7. Readings

- C3 **supported** / **not supported** by the rule in Section 5. Either way the AUC, interval and calibration are reported.
- P1: hits out of the scored cells and the permutation p-value. A cell flips from predicted-fail to not-fail, or the
  reverse, is named in the paper.
- If `faultloc` regresses toward 0 under `uniform` (an outcome `e2_ext` allows), P1 counts that cell as a miss.

## 8. Not covered here

- Dark Room DPT loggers on the A2 seeds: the workshop DPT groups have no T1 terms on disk, so they cannot enter the
  boundary fit. Either C1 computes them before this lock (then they join the fit), or DPT gets P1 cell predictions only,
  in `dpt_fork/`.
- BoxingGym loggers: `boxing_ext/` (plan Section 8, item 7).
- Pools with squared-error loss need a posterior-variance version of $x$; not part of this boundary.

## 9. Choices fixed at the lock

1. **x axis:** Bayes-error form (Section 5), not entropy.
2. **Fit set:** the 72 fine-tuned text groups of the workshop seeds. The open-model pool is not in the fit (3 groups per
   variant, and its per-logger test excess was never computed).
3. **Analysis scripts (mechanical change after the lock, allowed here):** `analyze_t1.py` and
   `analyze_logger_sweep.py` read `e2_eval` only. Before scoring, they get an `--experiments` option (to add
   `e2_ext_eval`) and an `--out` folder. Acceptance check, run and reported before `score`: with `e2_eval` alone they
   reproduce the committed workshop tables (`paper/workshop/tables/t1/`, `paper/workshop/tables/logger_sweep/`)
   exactly. The feature and outcome definitions in this file and in `scripts/logger_prospective.py` do not change.
4. **Primary C3 set:** all new groups; `curve` only is secondary (Section 5).

## 10. Compute

The sweep on the new seeds: 36 checkpoints x 3 loggers, one vLLM start per checkpoint, about 1 min each, so about
1 GPU-h with margin (plan budget for A3 text: 2 GPU-h). Fit and scoring are CPU.
