# Preregistration: more seeds for the fine-tuned text pools (ICML plan A1)

Status: binding once `LOCK.json` in this folder records the SHA-256 of this file and of `scripts/e2_ext_analysis.py`
and is committed. No stage-B or stage-C model has been trained when the lock is made. Later changes go to
`DEVIATIONS.md` in this folder. Written 2026-11-15.

## 1. Why

The workshop paper's fine-tuned pool (Qwen3-1.7B-Base, four recipes, checkpoints at 25/50/100%) has three seeds. At
$q = 0.5$ the `faultloc` excess is 0.27 [0.04, 0.49], above 0.10 in every seed, but the Holm-corrected seed-level test
gives $p = 0.11$ (suggestive). `clinic` (0.04) and `text bandit` (0.07) are inconclusive because their intervals reach
0.17 and 0.39. The reviews ask for 8 to 10 seeds.

## 2. What is unchanged

Everything in `protocol/llm/` (lock of 2026-10-14) is reused unchanged:
- environments, task generators, the locked validation and test manifests
- recipes, training settings, checkpoints, evaluation parts (`valid`, `test`)
- selectors, the bootstrap-weighted picks and the estimand

`protocol/llm/protocol.yaml` is not edited, so every final-split evaluation still verifies against the existing locks
and is logged in the test-access ledger. Only the seeds are new.

## 3. Design: three stages, combined

| Stage | Seeds | Status at the lock |
|---|---|---|
| A | s0, s1, s2 | done and analysed (workshop paper) |
| B | s3, s4, s5 | not trained |
| C | s6, s7, s8, s9 | not trained; runs only under the continuation rule (Section 6) |

Training runs go to `<run_root>/e2/<recipe>__s<k>`. Evaluations of stages B and C go to the new experiment
`e2_ext_eval`, so the workshop analysis (`e2_eval`) is not changed. The analysis pools both experiments
(`icrl llm analyze --experiments e2_eval e2_ext_eval --out <run_root>/llm_analysis/e2_ext/final`). This was checked
on CPU to give identical results to a single-folder analysis.

**Why a combination test.** Stage A was already tested, and the decision to add seeds was made after seeing it. Pooling
all seeds into one t-test would then inflate the type I error. The inverse-normal combination test (Bauer and Köhne
1994; Lehmacher and Wassmer 1999) keeps it, with weights fixed before any new data, whatever the reason for continuing.

## 4. Statistic

For seed $k$ and environment $e$, the effect $x_{k,e}$ is the primary H1 effect of the main protocol: the test loss at
$q = 0.5$ (`test_q50`) of the bootstrap-weighted offline pick (`S1_offline_curve`) minus that of the online pick
(`oracle_online`). It is `expected_loss` in `selection_outcomes.csv`, and it reproduces the paper's seed values.

For each stage $s$, $t_s$ is the one-sample t statistic of the stage's seed effects. Its one-sided p-value against 0
gives $z_s = \Phi^{-1}(1 - p_s)$. The weights are fixed in proportion to the square root of the stage sizes:
$w_A = w_B = \sqrt{0.3}$, $w_C = \sqrt{0.4}$.

- Look 1, after stage B: $Z_1 = (w_A z_A + w_B z_B) / \sqrt{w_A^2 + w_B^2}$.
- Look 2, after stage C: $Z_2 = w_A z_A + w_B z_B + w_C z_C$.

Stage A at the lock: `faultloc` $z_A = 2.091$ (one-sided $p = 0.0182$), `clinic` $p = 0.139$,
`text bandit` $p = 0.209$.

## 5. Boundaries and multiplicity

Familywise one-sided $\alpha = 0.025$ (two-sided 0.05, as in the main protocol) over the eligible environments.
Eligibility uses the main protocol's rule: the best candidate's validation use score is at least 0.25, computed on all
seeds analysed.

Within each environment, Lan-DeMets O'Brien-Fleming spending at information fraction 0.6. Holm step-down is applied with
the graphical method of Maurer and Bretz (2013): an environment is tested at $\alpha / m$, where $m$ is the number of
eligible environments not yet rejected. A rejection passes its level to the rest, at the same look and at later looks.

| Level | Look 1 boundary $c_1$ | Look 2 boundary $c_2$ |
|---|---|---|
| 0.025 / 3 | 3.2119 | 2.4037 |
| 0.025 / 2 | 3.0205 | 2.2543 |
| 0.025 | 2.6686 | 1.9810 |

`scripts/e2_ext_analysis.py` recomputes these and checks them against `LOCK.json`.

## 6. Continuation rule (stage C)

After look 1, run stage C unless every eligible environment is already decided. An environment is decided if it is:
- rejected at look 1,
- futile ($Z_1 \le 0$), or
- a bounded null (the 95% t interval over the six seeds lies below 0.10).

Futility is non-binding, so continuing never inflates the type I error. Simulation at the lock, with stage-A estimates
for `faultloc`, gives a stopping probability of 0.10 to 0.31 at look 1 and power of 0.97 to 1.00 by look 2.

## 7. Readings (labels of the paper, Section 3)

All intervals are 95% t intervals over every seed analysed (6 or 10):
- **established:** the environment is rejected and its interval lies above 0.10
- **suggestive:** the estimate exceeds 0.10 without a rejection
- **bounded null:** the interval lies below 0.10
- **inconclusive:** anything else

## 8. Secondary (not part of the test)

- the T1 split (Proposition 2) per seed (`paper/workshop/scripts/analyze_t1.py`)
- $\mathrm{Cov}(U, D)$ and $\kappa$ per seed
- stage-B-only and stage-C-only estimates (an independent replication)
- the naive pooled seed-level t-test, labelled as such
- the other test splits ($q = 0.05$, 0.95)

## 9. Compute

About 2.7 GPU-h per seed (measured: training 2.1, evaluation 0.6) on one RTX PRO 6000:
- stage B: about 10 GPU-h with margin
- stage C: about 13 GPU-h

Jobs run serially (two vLLM servers clashed in E2).

## 10. Queues

- `queues/icml_e2_ext_stage1.yaml`: lock check, data, training, evaluation, analysis, look 1.
- `queues/icml_e2_ext_stage2.yaml`: the same for stage C, run only if look 1 says so.
