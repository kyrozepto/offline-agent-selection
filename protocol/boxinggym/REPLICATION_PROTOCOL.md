# Preregistration: confirmatory replication of the BoxingGym peregrines misranking

Status: **locked when `REPLICATION_LOCK.json` (same folder) records this file's SHA-256 and the hashes of the pinned
code, and is committed**, before any episode of the `replication` split runs. Changes after the lock go to
`REPLICATION_DEVIATIONS.md` with the date and the reason. Written 2026-10-24.

## 1. Question and why

The zoo study (`ZOO_PROTOCOL.md`, lock `153e9db08bf0`, eligibility frozen in commit `38d3dab`) found that in
peregrines the offline selector's validation pick, Qwen3-32B-FP8, had a higher online log-error ratio on 60 test
tasks than the online selector's pick, Phi-4: excess 0.37, 95% CI [-0.02, 0.80], Holm p = 0.12. The paper reports
this as suggestive. This study asks one question on fresh tasks with everything frozen beforehand:

> Does selecting by the supplied-history (offline) score cause an online excess error above the practical threshold
> of 0.10 in BoxingGym peregrines?

BoxingGym draws task parameters from the environment's own prior, so there is no task-frequency shift.

## 2. What is frozen

- **Picks**: offline pick `qwen3-32b-fp8` (`Qwen/Qwen3-32B-FP8`, revision `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`)
  and online pick `phi4` (`microsoft/phi-4`, revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`), both chosen on
  zoo validation and recorded in `runs/boxing/zoo/eligibility.json`. No selection is redone.
- **Serving and episodes**: `configs/llm/zoo/lean.yaml` and its revisions file, vLLM 0.32.0, `--max-model-len
  8192`, temperature 0, 512 completion tokens per turn, thinking off for Qwen3, goal `direct` with the prior
  included, `T = 10` experiments, 10 evaluation questions, the harness and the eight documented harness changes of
  the zoo study, BoxingGym pinned at `b43e38cb03d09c13efa9cf4d9bae740d51157bfd`.
- **Code**: the files listed in `scripts/boxing_replication_lock.py` (`PINNED`) at the lock commit. The queue's
  first job fails if any of them, or this file, changed.

## 3. Tasks

- Environment: peregrines only.
- Split `replication`: seeds 5000 to 5999, task indices 0 to 999, in index order. No study has used these seeds
  (validation 1000+, test 2000 to 2059, shifted 3000+, pilot 9000+, train 10000+). The split is blind in `run.py`.
- Modes: `online` for both picks, and `zero` for the offline pick only, so that the zero-data swap exists for every
  task (an unparsed answer takes that swap's error, zoo Section 4). No offline, shuffled or logger episodes are run.

## 4. Outcome

For task i, with `E` the mean error over the ten questions of the online episode (squared error, unparsed answers
replaced by the zero-data swap's error, context-overflow episodes counted as all unparsed, zoo deviation D2):

    d_i = log(E_i[qwen3-32b-fp8] + eps) - log(E_i[phi4] + eps),    eps = 15.234 (zoo Section 4)

This equals the zoo's paired excess `e_online(offline pick) - e_online(online pick)`, because the Bayes-reference
term of the log-error ratio is shared by both picks and cancels. Estimand: `delta = E[d_i]`.

## 5. Completeness

A task counts when both online episodes are final (ok or context overflow) and its zero swap exists. A look runs
only when at least 95% of its planned tasks count; otherwise the missing episodes are rerun first (they resume).
Tasks still missing after three reruns are excluded and listed in the look record, and the information fractions
use the actual counts.

## 6. Hypothesis and group-sequential test

- `H0: delta <= 0.10` against `H1: delta > 0.10`, one-sided `alpha = 0.05`. This is the only confirmatory
  hypothesis, so there is no multiplicity correction.
- Looks after 300, 600 and 1000 counting tasks (information fractions 0.3, 0.6, 1.0).
- Statistic at look k: `Z_k = (mean_k - 0.10) / (sd_k / sqrt(n_k))`, sample standard deviation over the counting
  tasks of indices 0 to n_k - 1.
- Efficacy boundaries from the Lan-DeMets O'Brien-Fleming-type spending function
  `alpha(t) = 2 - 2 Phi(z_{0.975} / sqrt(t))`: z = 3.393, 2.281 and 1.680 (cumulative alpha 0.00035, 0.0114, 0.05;
  `python -m icrl_misrank.boxing.replication boundaries`). Recomputed with the actual fractions if counts differ.
- **Efficacy**: stop and declare the replication confirmed at the first look with `Z_k > c_k`.
- **Futility** (looks 1 and 2): stop if `Z_k < 0`, i.e. the mean is at or below 0.10. Futility is non-binding in
  the boundary computation (conservative), but we commit to stopping.
- **Final look**: `Z_3 > c_3` confirms; otherwise not confirmed.
- **Adjusted interval**: the repeated confidence lower bound `mean_k - c_k * sd_k / sqrt(n_k)` at the stopping look.
  "Confirmed" is equivalent to this bound exceeding 0.10.
- Each look is computed once by `python -m icrl_misrank.boxing.replication look k`, which refuses to recompute a
  look, to skip one, or to continue after a stop, and writes `analysis/look<k>.json`.

Operating characteristics, from 4,000 resamples of the zoo's 60 paired test differences (sd 1.63) shifted to each
true delta (`python -m icrl_misrank.boxing.replication power`):

| true delta | P(confirmed) | P(futility stop) | expected tasks |
|---|---|---|---|
| 0.37 | 0.998 | 0.002 | 520 |
| 0.30 | 0.977 | 0.015 | 650 |
| 0.25 | 0.867 | 0.061 | 745 |
| 0.20 | 0.589 | 0.165 | 804 |
| 0.10 | 0.043 | 0.638 | 588 |

The zoo estimate 0.37 is optimistic (blocks 0.08 and 0.67, median 0.17), so the design is sized for a true excess
near 0.25.

## 7. Descriptive results (not tests)

At the stopping look: median, 20% trimmed mean, share of tasks with `d_i > 0`, an unadjusted BCa 90% interval of
the mean, and the means of consecutive 300-task blocks. The replication is not pooled with the zoo's 60 test tasks.

## 8. Procedure and administrative stops

1. Commit this file, `REPLICATION_LOCK.json` (`python scripts/boxing_replication_lock.py lock`) and the pinned code.
2. Run `queues/boxing_replication.yaml` (`notebooks/colab_boxing_replication.ipynb`). It checks the lock, runs each
   look's episodes, the zero-data swaps (CPU) and the look, and runs no episode after a stop.
3. Before a look is computed, nobody reads error values: `scripts/boxing_replication_status.py` shows only counts,
   markers and the look decisions, and the split is blind in `run.py`.
4. If the GPU quota or the paper deadline (15 Nov 2026) ends the study before the next planned look, the last
   look becomes final through `look k --administrative-final`. It uses the complete prefix of task indices (not
   whichever tasks happened to finish) and spends all remaining alpha (that look's fraction is set to 1). Such a stop
   depends only on compute and time, never on data.

## 9. Reporting

Whatever the outcome, the paper reports the decision, `n`, the mean, the repeated confidence lower bound and the
descriptive results, and updates the evidence table: **confirmed** moves BoxingGym peregrines from suggestive to an
established failure without frequency shift; **not confirmed** or **futility** is reported as a failed replication,
with the estimate, and the zoo result is described accordingly.

## 10. Compute

About 10 GPU-seconds per Phi-4 online episode and 6.5 per Qwen3-32B online episode (zoo latency divided by the
concurrent requests), plus zero-mode episodes and model start-up: about 3 GPU-hours at 600 tasks and 4.5 to 5 at
1000, on one RTX PRO 6000 Blackwell (96 GB, Colab G4). Weights stay cached between looks.
