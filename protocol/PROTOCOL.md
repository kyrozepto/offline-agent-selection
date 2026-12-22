# Preregistration: When Offline Adaptation Tests Misrank Online Learners

| | |
|---|---|
| Version | 1 (draft) |
| Created | 2026-10-09 |
| Revised | 2026-10-09, before any GPU run, after the novelty audit (docs/10): H3/H4 framing, probe safeguards, criterion (f), rule R3_probe |
| Revised | 2026-10-09, after the pilot, before locking (section 9): H1 candidate pool (pretraining recipes x checkpoints), matched-curve selectors, own-action probe |
| Revised | 2026-10-09, after pilot2, before locking (section 9): H1 estimand = expected pick over validation resamples (argmin as sensitivity), secondary hypothesis H5 (own-action probe), R3 interpretation written in advance |
| Finalised | 2026-10-09 (after `pilot2`, before `icrl lock`) |
| Machine-readable twin | `protocol/protocol.yaml` (the analysis reads thresholds from it) |
| Code | this repository, commit recorded in each `LOCK.json` |

This document is written **before** any GPU training. Section 9 is completed after the pilot and
before the final test splits are locked. Any later change goes to `DEVIATIONS.md`.

## 1. Claim under test

Under shifts toward rare tasks, offline adaptation tests can select agents that use corrective
evidence well but fail to collect it within their interaction budget. *This is a hypothesis; no
result exists yet.*

## 2. Hypotheses and predeclared tests

| | Test | Evidence against |
|---|---|---|
| **H1** offline selection | Per training seed, among every pretraining recipe x checkpoint (25/50/100 %) of the same DPT (bandit: default mixture / random loggers / adaptive learners; Dark Room: random transitions / random episodes / Q-learner episodes), select once with logger histories (offline) and once with self-collected histories (online), on the same 1,000 validation tasks at q = 0.50 and the same observation counts (matched adaptation curve: 16/64/128 pulls, 1/3/10 episodes); evaluate both picks on untouched paired test tasks. Estimand: each selector's *expected* pick - its pick frequencies over 2,000 bootstrap resamples of the validation tasks (within regime strata, the same resample for both selectors) weight the candidates' test losses; a robust pick has frequency 1 and equals the plain argmin, which is reported as a sensitivity analysis. Secondary (as first preregistered): within each run, its own three checkpoints, full-length scores | no practically relevant online difference, or the offline pick also wins online |
| **H2** evidence collection | Fork identical histories (bandit: after 32 steps, 16 forced balanced pulls; Dark Room: after episode 2, one systematic-search episode); same frozen model and remaining budget afterwards; controls: drop the forced observations, mask native observations, redundant block | exploration adds informative observations but does not improve later decisions |
| **H3** learned confidence | Explicit Gaussian prior controller: hold mean and weights fixed, multiply only the prior variance by 1, 4, 16; 2x2 learned/corrected mean x learned/widened variance | the effect requires changing the mean, or only occurs with artificially shrunk variance |
| **H4** predictable boundary | Fit the finite-budget diagnostic `D` on validation tasks; test calibration and discrimination on held-out shifts, budgets and the gap-0.10 family | no better than prior error alone, prior variance alone, initial action entropy, or a 16-step pilot |
| **H5** own-action probe (secondary, bandit; added after pilot2) | Per training seed, across the bandit pool's 9 candidates (3 recipes x 3 checkpoints): probe score = mean over the 1,000 validation tasks of log P(candidate \| 0 safe pulls) - log P(candidate \| 16 safe pulls) (probabilities floored at 1e-6); Spearman rho with the candidate's mean online terminal loss on the primary test split. One-sample t interval over the seeds except seed 0 (pilot2's seed 0 generated the hypothesis); supported if the 95 % interval lies above 0. Descriptive: the same correlation for the offline validation scores (matched curve and full length), on recipe means, and with seed 0 included | the 95 % interval includes or lies below 0 |

H1 and H2 are the core claims; H3 is a mechanism study within the explicit controller; H4 is a
secondary prediction study; H5 is a secondary mechanism prediction (a single test outside the Holm
families; it never sets the verdict). The pilot2 data that motivated H5 also show the offline
matched-curve score ranking the bandit pool about as well as the probe (seed-0 rho 0.90 vs 0.88), so
H5 claims only that the probe predicts online loss, not that it beats the offline score. Not all four need to succeed for a useful finding; claims are narrowed
to the evidence obtained.

**Relation to prior work (novelty audit, docs/10_novelty_audit.md, 2026-10-09).** No audited paper
selects checkpoints by supplied- versus self-collected evaluation (H1) or forks a shared history
into a budget-matched forced-exploration block with an evidence-removal control (H2). H3's mechanism
is stated as a theorem in the SPICE workshop paper (Berkes et al., ContinualRL @ RLC 2026, Prop. 3.3:
a confident, pessimistic prior blocks the optimal arm under any fixed exploration level), so H3 is
reported as an empirical confirmation on a learned prior. H4's `D` has the functional form of that
paper's recovery condition (Cor. 3.4); H4 claims only `D`'s empirical calibration and
discrimination, and is compared with the SPICE recovery ratio and warm-start term (hidden-mean
diagnostics) as well as the simpler predictors above.

## 3. Design

- **Task families:** two-arm bandit with an uninformative safe arm (delta = 0.20, sigma = 0.20,
  b ~ U[0.35, 0.65] observable, action permutation) and 5x5 Dark Room (centre start, 20-step
  episodes, 10 episodes, mirrored common/rare goal sets at distance 2). Details: docs/02.
- **Shift:** training q = 0.05; tests at q = 0.05 (control), **0.50 (primary)**, 0.95 (stress);
  support fixed.
- **Methods:** DPT on both families (5 seeds each) on three pretraining recipes per family (the H1
  candidate pool; docs/04), CV-ICRL Dark Room variant (5 seeds), learned
  Gaussian prior probe (5 fits); references: tuned UCB, tuned broad-prior TS, exact structured
  posterior (q prior 0.05 and 0.5), systematic search, PSRL, oracle (bound only). Safeguards:
  temperature, scheduled exploration, forced start (DPT, CV-ICRL); for the prior probe the SPICE
  workshop schedule `beta_t = kappa sqrt(log t)` (kappa in {3, 4, 5, 6}), constant optimism, a
  prior-variance floor, additive widening and initial pulls (docs/03 section 3) - strengths tuned
  on validation only, each safeguard alone. Prior widening x1/x4/x16 is the H3 manipulation, not a
  tuned safeguard.
- **Budgets:** bandit T = 128; Dark Room 200 steps.
- **Splits:** train 10,000 (q = 0.05), valid_id 1,000 (q = 0.05), valid 1,000 (q = 0.50), pilot
  3 x 200, final test 3 x 200 per family; stratified evaluation splits; disjoint seeds; manifests
  committed with hashes; final tests locked after the pilot.

## 4. Outcomes

- **Primary:** normalised terminal decision loss after T observations (bandit: next-action mean
  reward gap / delta; Dark Room: normalised return deficit of a fresh-start continuation).
- **Secondary:** cumulative normalised pseudo-regret (bandit) / normalised trial regret (Dark
  Room), goal discovery, post-discovery navigation, informative observations collected,
  recovery-time curves (right-censored), sufficient dose, prior calibration, H4 AUC/Brier/ECE.

## 5. Statistics

Seed = unit of replication. Paired task effects averaged within seed; 95 % t interval over the 5
seed means; hierarchical paired bootstrap (seeds, then tasks) as sensitivity analysis; one-sample
t tests with Holm correction across the two primary families for H1 (bandit/DPT pool, Dark Room/DPT
pool) and for H2 (bandit/DPT, Dark Room/DPT). The H1 per-seed effect is the expected-pick estimand
(section 2; bootstrap replicates, strata and generator seed fixed in `protocol.yaml`); the plain
argmin effect is reported next to it as a sensitivity analysis. H5 is one secondary test (alpha 0.05,
no multiplicity correction, seed 0 excluded). All other comparisons are exploratory. Effect sizes with intervals are always shown.

## 6. Thresholds (provisional; finalised in section 9)

| | Value |
|---|---|
| meaningful selection failure | 0.10 normalised terminal decision loss (mean >= 0.10, CI excludes 0, >= 2 seeds above) |
| supplied evidence corrects | loss <= 0.10 |
| recovery | probe <= 0.10 at two consecutive probes |
| sufficient dose | loss <= 0.10 at two consecutive doses |

## 7. Decision rules

As in docs/06 section 5 (R6, R1, R4, R3, R5 in precedence order; R2 and R3_probe for H3 - the
latter reports a validation-tuned probe safeguard, such as the SPICE schedule, that removes the
probe's own failure; neither sets the verdict), evaluated
mechanically by `icrl analyze`. Evidence collection is called the leading explanation only if the
model uses supplied information, matched exploration improves later decisions, the retained
evidence matters, a redundant block does not explain the gain, and the effect survives
context-length and state-location controls. The first, third and fourth conditions together are
reported as criterion (f): they rule out the rival explanation that the model misreads its own
histories (CV-ICRL's "contextual ambiguity").

**If R3 applies (interpretation fixed before locking).** pilot2 suggests R3 is a likely outcome: a
tuned temperature cut the Dark Room default DPT's loss from 0.158 to 0.020, and a forced start
removed the failure for every bandit recipe. If R3 fires, the H1 and H2 effects are still reported
unchanged, and the named safeguard (with its validation-tuned strength) is reported as the
explanation. The claim narrows from "offline selection fails" to "offline adaptation tests cannot
tell which candidates need an exploration safeguard"; no new method is proposed. Safeguard strengths
stay tuned on validation only; nothing about R3 or the thresholds changes in response to pilot2.

## 8. Exclusions and conduct

- A run with a non-finite loss is restarted once with the same seed; a second failure is reported,
  not replaced. No seed, task or checkpoint is dropped after seeing test results.
- Pilot splits are never pooled with final test splits; pilot results are reported separately.
- Tuning uses validation splits only. Final test splits are evaluated once per run (ledger).
- Every GPU job, including failed ones, is recorded in the GPU-time ledger.

## 9. Finalisation after the pilot (fill in before `icrl lock`)

| Item | Value | Reason |
|---|---|---|
| date | 2026-10-09 (pilot); 2026-10-09 (pilot2, ~31 min wall on the Blackwell) | |
| pilot experiment name(s) | `pilot` (seed 0, all methods); `pilot2` (seed 0, the H1 pool) | `pilot2` checks the revised H1 design before locking |
| pilot go/no-go results | `pilot`: all five checks PASS (bandit and Dark Room learn and use supplied evidence; the anchor reproduces DPT); `pilot2`: all four learning checks PASS (the anchor is not rerun); all six H1 pool members trained and scored (pool complete, 9 candidates per family) | |
| task-level SD of terminal loss at q = 0.5 (bandit / Dark Room) | `pilot` 0.463 / 0.219; `pilot2` 0.462 / 0.369 | from `pilot_report.md`. The Dark Room rerun of the same seed changed as much as a new seed would (docs/09); the larger SD is used below |
| final thresholds | keep 0.10 (selection failure, correction, recovery, dose) | with 200 test tasks the per-seed standard error is ~0.033 (bandit) and ~0.026 (Dark Room, pilot2 SD), well below 0.10; nothing in the pilot suggests 0.10 is unreachable or noise-level |
| changes to schedules / scale / episode length | none to schedules or scale. **H1 design revised** (section 2): candidate pool = pretraining recipes x checkpoints; selectors = matched adaptation curves; the within-run test stays as a secondary. New exploratory own-action probe | (1) the bandit DPT's validation loss is flat from ~10 % of training, so its 25/50/100 % checkpoints are nearly the same model and the within-run test has almost no candidates to rank; (2) the full-length offline score was ~2e-5 for every bandit checkpoint, so the offline selector ranked by noise; (3) the pilot DPT reads its own safe pulls as evidence (P(candidate) 0.043 -> 0.007 after 16 safe pulls; Bayes 0.05), a property of the pretraining contexts that offline tests cannot see. Decided on pilot splits only, before any final test access |
| changes after `pilot2` | **H1 estimand**: expected pick over 2,000 stratified resamples of the validation tasks, for both selectors (section 2); plain argmin kept as the sensitivity row `<pool>[argmin]`. **H5** added as a secondary hypothesis (section 2); the own-action probe now also runs on the validation tasks (`own_action.csv.gz`, split `valid`). **R3 interpretation** written in advance (section 7). Thresholds, schedules, scale, pools and selectors unchanged | (1) the Dark Room offline pick was decided by a 2e-6 score gap with standard error 4e-6 (bootstrap: episodic@100 % 72 %, default@100 % 28 %); under argmin a seed's effect would be 0 or ~0.16 by chance, under the expected pick it is 0.044. The change does not favour a direction: it removes selection luck both ways, and a robust pick (bandit: the offline pick is identical in all 2,000 resamples) is unchanged. Reporting the argmin row keeps the preregistered analysis visible. (2) The probe ordered the three bandit recipes exactly as online loss did (seed 0); seed 0 is excluded from the H5 test because it generated the hypothesis. (3) Tuned safeguards removed most of the failure in pilot2. Decided on pilot splits only, before any final test access; pilot2 re-analysed locally with the new code (`artifact/pilot2/analysis/pilot_prelock_reanalysis`: Dark Room 0.044, bandit 0.000, argmin rows unchanged) |
| GPU hours used by the pilot (`icrl ledger`) | GPU session hours (quota charged): 0.98 h on the Colab Blackwell - `colab_pilot` 0.42 h, `colab_pilot2` 0.55 h, plus a 0.01 h re-run session that skipped every finished job; summed GPU job time 2.95 h (27 jobs, up to 4 in parallel). The CPU smoke test (`local_smoke`) took 0.25 h. Ledger copy: `artifact/gpu_time.jsonl` | |
| projected hours for the locked matrix (`icrl estimate`) | `pilot2` estimate (Colab G4 Blackwell): core 7.1 h, +25 % contingency = 8.8 h, optional 1.2 h; Kaggle 2x T4: core 10.6 h (13.2 h with contingency). The validation-split probe adds forward passes only | budget 30 h (Colab), 180 h (Kaggle): fits |

Signed: ____
