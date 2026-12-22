# Preregistration v2: Offline Evaluations Select Against Exploration (LLM agents, Lean tier)

| | |
|---|---|
| Version | 2 (final, 2026-10-14) |
| Created | 2026-10-13 |
| Scope | the LLM-agent study of docs/14_scale_up_plan.md, **Lean tier** (docs/15_lean_plan.md) |
| Machine-readable twin | `protocol/llm/protocol.yaml` (the analysis reads every threshold and selector from it) |
| Predecessor | v1 (`protocol/PROTOCOL.md`, locked 2026-10-09): the DPT "model organism", unchanged |
| Code | this repository; the commit is recorded in each `manifests/<env>/LOCK.json` and in `E5_LOCK.json` |

Written **before** any LLM evaluation. Section 9 is completed after the pilot (`queues/llm_pilot.yaml`) and
before `icrl llm lock --all`. Any later change goes to `protocol/llm/DEVIATIONS.md`.

## 1. Claim under test

Static, replay or supplied-history evaluations score how well an agent **uses** evidence; deployment also
scores how well it **collects** evidence. Post-training that sharpens beliefs improves the offline score and
hurts collection on rare hypotheses, so selecting on the offline score systematically prefers
under-exploring checkpoints when the frequency of rare hypotheses shifts. *Hypothesis, not a result.*

The DPT organism (v1) found the failure in one of two families (Dark Room 0.508, bandit 0.009). Its saved
validation scores show the predicted sign of the pool covariance Cov(use error, collection deficit)
(negative in 4/5 Dark Room seeds, positive in 5/5 bandit seeds; `icrl llm theory`), but the stricter linear
threshold (kappa > 1) only in 2/5 Dark Room seeds. That diagnostic is therefore treated as a direction check,
not as a predictor of selection-level regret.

## 2. Contributions and their tests

| | Claim | Test | Evidence against |
|---|---|---|---|
| **C1** theory | Offline scores are blind to collection (Prop. 1); pool-level rank agreement is governed by Var(U) + Cov(U, D), the deficit scales with the shift and depends on the budget (Prop. 2) | closed forms in `theory/misranking.py`, verified against simulation (tests) and evaluated on the organism and on every LLM pool (`c1_covariance__*` tables) | the sign of Cov(U, D) does not separate pools with and without selection failure |
| **C2** zoo | Misranking occurs for open LLM agents under frequency shift; its trend with scale and post-training stage is measured | E1 zoo (12 models <= 14B, OLMo 3 base -> SFT -> DPO -> RLVR, 2 thinking, one 32B probe): selection regret and Kendall tau of every selector, per environment (descriptive; task-bootstrap intervals) | offline and online rankings agree in every environment |
| **C3** recipes (PRIMARY) | Specific post-training recipes cause it | E2 controlled Qwen3-1.7B pool, H1 below | no practically relevant online difference, or the offline pick also wins online |
| **C4** causal split | Online loss splits into missing versus misused evidence | E3 forks (control / explore_retain / explore_drop / control_mask / redundant; information contrast) and the collector x exploiter swap with exact-Bayes oracles, on each e2 seed's offline and online picks and 4 zoo models | retaining exploration does not improve decisions, or the failure is misuse rather than missing evidence |
| **C5** cheap probe | A probe rule recovers the online ranking at <= 10 % of the online-evaluation cost, prospectively | E5: rule fitted on e2 + zoo validation data, hashed (`E5_LOCK.json`), then applied to a held-out pool (OLMo 2 stages) and an unseen environment (`clinic_heldout`), compared with S1-S4 at matched validation compute | the locked rule's selection regret is no better than S1's at matched compute |

**H1 (primary, C3).** Per e2 seed and environment, among the 12 candidates (4 recipes x 25/50/100 %
checkpoints), select once by S1 (supplied-history matched curve) and once by full online play (oracle) on the
same 150 validation tasks at q = 0.50; score each selector by the expected test loss of its pick over 2,000
stratified bootstrap resamples of the validation tasks (the plain argmin is a sensitivity row); the effect is
the paired per-task difference (S1 pick minus oracle pick) on the untouched test split. 95 % t interval over
the 3 seeds plus a hierarchical bootstrap; Holm at the primary split q = 0.50 over the environments that
pass the use floor (section 9: an environment whose best e2 candidate cannot use supplied evidence is
reported as exploratory).

**H2 (C4).** On the offline-selected candidate of each seed: explore_retain minus control (terminal loss) and
the information contrast (retain - drop) - (control - mask); Holm over environments.

**H5 (secondary).** Spearman rho between S5 own-action drop and online test loss within each e2 seed;
t interval over seeds above 0.

## 3. Design

- **Environments (Lean: 3)**, procedurally generated (contamination-free names), exact Bayes posteriors,
  plausible-but-uninformative trap, coupled outcome tables (docs/15 section 3):
  `text_bandit` (T = 16; the organism's bandit in words, with running per-lever tallies), `clinic` (1 common + 2 rare conditions, T = 6),
  `faultloc` (6 stages, T = 5). Held-out for E5 only: `clinic_heldout` (veterinary, 1 + 4 conditions, a second
  trap, T = 7).
- **Shift:** every training set q = 0.05 (stated in the task text as the historical base rate); tests at
  q = 0.05 (control, 100 tasks), **0.50 (primary, 150)**, 0.95 (stress, 100); validation q = 0.50, 150 tasks.
- **Policy:** the model's distribution over option labels (constrained decoding by next-token log-probs),
  sampled at temperature 1 with coupled per-task uniforms; answers scored without sampling (expected 0/1 loss).
- **Selectors** (all on the same validation tasks): S1 supplied-history decision loss (uniform public logger,
  lengths T/4, T/2, T; matched curve = mean; full = length T); S2 teacher-forced NLL on a held-out demo mixture
  (info-gain, MAP-greedy, logger->answer); S3 full-information static QA; S4 cost-matched short online pilot
  (first n validation tasks, n matched to S1's decisions); S5 cheap probes on the probability scale (own-action drop
  p_explore_0 - p_explore_4 after trap steps, non-exploration 1 - p_explore_4, empty-context belief entropy); oracle = online play on all validation tasks.
- **Pools:** e2 (primary; 3 seeds); zoo; olmo3_stages; olmo2_stages (E5 held-out only).
- **E2 recipes** (Qwen3-1.7B-Base, full fine-tune, q = 0.05, 3 seeds; the seed draws the training-task subset,
  the experts' randomness and the data order): `sft_infogain`, `sft_greedy` (~ dpt_learners),
  `sft_answer_only` (the offline objective), `grpo_outcome` (multi-turn GRPO, outcome reward, ~100 steps).
  Fallback if GRPO is unstable in the pilot: `rft_outcome` (rejection-sampling FT), decided before the lock.

## 4. Statistics

The training seed is the unit of replication for e2 (3 seeds; wide intervals are a stated limitation). Task
count improves precision about environments only. Zoo results are one group per environment: task-bootstrap
intervals, descriptive. Everything not listed under H1 / H2 / H5 is exploratory.

## 5. Thresholds and gates (docs/15 section 7)

- Meaningful selection failure: 0.10 normalised terminal loss (TBD after the pilot, as in v1).
- **Gate A (week 2-3, pilot):** at least one environment with an offline/online rank flip whose interval
  excludes 0. Fail -> redesign the trap, or reframe as "when offline evaluations are safe".
- **Gate B (week 7-9):** some recipe has Cov(U, D) < 0 and an H1 effect above threshold. Fail -> lean on the
  zoo and report the boundary.

## 6. Exclusions

As in `protocol.yaml: exclusions` - no candidate, seed, task or checkpoint is dropped after seeing test
results; zoo models failing the format check (median label mass < 0.5) are excluded before any test
evaluation; pilot splits are never pooled with final splits.

## 7. Locking and test access

`icrl llm lock --all` (refused while this protocol is a draft) freezes every environment's final test
manifests with the hash of `protocol/llm/protocol.yaml`. Every final-split evaluation verifies the lock and is
recorded in `<run_root>/ledger/test_access.jsonl`. The E5 rule is fitted on validation data only and locked
(`icrl llm lock-rule`) before any held-out candidate is evaluated; it is never refitted.

## 8. Deviations

Any change after locking is written to `protocol/llm/DEVIATIONS.md` with date, reason and the results it
could affect, and evaluated with `--allow-protocol-change`.

## 9. To finalise after the pilot (before the lock)

- [x] Gate A outcome (pilot analysis `llm_analysis/llm_pilot/pilot/`). **Passed** (decided 2026-10-14):
      clinic q = 0.95 zoo rank flip, 0.256 (95 % CI 0.176-0.334) with `S1_offline_curve`, reproduced by the
      re-pilot; under the `S1_offline_full` sensitivity selector it is 0.018 (0.012-0.023), so the flip exists
      under both but its size depends on the offline protocol (both rest on a qwen3-8b / llama3.1-8b near-tie).
      Not significant at the primary q = 0.50 (0.079, -0.004-0.160); faultloc 0 and text_bandit ~0 everywhere.
      The zoo is descriptive (C2); the confirmatory evidence is H1 on the e2 pool.
- [x] Selection-failure threshold (keep 0.10 unless the pilot's loss scale argues otherwise). **Kept at 0.10**:
      terminal losses span 0-1 and the pilot's zoo H1 effects range 0-0.26, so 0.10 separates a material
      failure from the near-ties seen in faultloc and text_bandit.
- [x] Environment parameters (budgets, test accuracies, trap rates) if a family is at floor or ceiling for
      every pilot model - changing them regenerates the manifests (allowed only before the lock).
- [x] GRPO vs RFT for the e2 RL recipe (pilot smoke: reward rises, no collapse of label mass).
      **GRPO.** Re-pilot, 30 steps: mean reward 0.41 (first 10) -> 0.53 (last 10), 216-256 of 256 episodes with a
      non-zero advantage every step, no tokenisation rejection; RFT stays unused.
- [x] Zoo list refresh (newest open families; `icrl llm zoo --check --pin`). 24/24 hub ids accessible; the
      re-pinned revisions equal the pilot's (`configs/llm/zoo/lean.revisions.json` unchanged). The list is kept
      as planned in docs/15 (no family added after the pilot).
- [x] Measured compute (`icrl llm estimate` with the pilot's benchmarks) fits the 75 GPU-h Lean budget.
      27.0 GPU-h with 20 % contingency. E2 training now uses measured seconds per step
      (`plan_lean.yaml: train_measured`; SFT 2.0 s, GRPO 34 s + 15 % for text_bandit's longer prompts):
      SFT 3.1, GRPO 3.3 GPU-h for 3 seeds.
- [x] Pre-lock changes made after the pilot (2026-10-14), confirmed by the re-pilot (`queues/llm_repilot.yaml`):
      - SFT / GRPO tokenisation: base-style answer labels `" 1"`..`" 9"` are two tokens for Qwen (`" "`, `"1"`);
        every SFT transcript was rejected (`sft-smoke` failed) and GRPO dropped every episode and took no
        update. Training now supervises the label token after the shared separator (`tokenize_marked`),
        which matches the backends' sequence scoring; prompts and evaluation are unchanged. GRPO now fails,
        as SFT does, if more than 1 % of episodes are rejected.
      - S5 probes moved from the organism's floored log scale to the probability scale: in the pilot
        qwen3-1.7b had p_explore_4 < 1e-5 on ~92 % of tasks, so the log features measured the 1e-6 floor
        (13.8) and would dominate the E5 ridge fit. The log forms are kept as `*_log` diagnostics.
      - `check-backend` reports median / p95 / share > 0.05 of the per-prompt |p_vllm - p_hf|, total
        variation and argmax agreement (the pilot recorded only the max: 0.38 for qwen3-1.7b and gemma3-4b).
      - Choice scoring (`ChoicePlan`, `tokens.split_label`): labels sharing a separator are scored from one
        pass over `prompt + separator` instead of one sequence per label. Scores are unchanged (exact sequence
        log-probabilities; tested against brute force, max |diff| 1e-6), ~57x faster on base-style answer
        prompts in HF (GRPO rollouts) and prefix-cached under vLLM (e2 evaluation). `label_mass` of
        base-style answer prompts is now measured (p(separator) x sum p(label)) instead of nan; it remains
        nan under vLLM's processed logprobs.
- [x] Pre-lock changes made after the re-pilot (2026-10-14), written before `queues/llm_repilot_bandit.yaml` ran:
      - Diagnosis (re-pilot, `llm_repilot`, valid q = 0.50): on identical full-length supplied histories (S1),
        the normalised use score (L0 - L) / (L0 - L_bayes) of the best zoo model was 0.57 in clinic, 0.13 in
        text_bandit and 0.08 in faultloc. In text_bandit the models collected evidence (about 7 informative
        pulls of 16; Bayes on their own histories 0.11-0.25) but answered at 0.46-0.55, so the environment could
        not rank anything. In faultloc they also collected (4-4.7 informative of 5) and also misused.
      - text_bandit renders a running per-lever tally (pulls, points, observed rate) after every shown pull
        (`tally: true`). Raw histories are known to defeat in-context bandit play and summarised histories to
        fix it (Krishnamurthy et al., NeurIPS 2024). The counts are a sufficient statistic: tasks, coupled
        outcomes, Bayes references and manifest files are unchanged (only the generator signature changes).
        Hidden fork steps are not counted.
      - S3 in text_bandit shows the informative lever 16 times (`fullinfo_reps: 16`, one budget of pulls). With
        the default 2, Bayes itself scored 0.50 on S3 (no information); with 16 it scores 0.11 (clinic 0.09,
        faultloc 0.03 at the default).
      - **H1 environment rule** (`protocol.yaml: primary.h1.eligibility`): an environment is in the H1 Holm
        family if the mean over e2 seeds of the best candidate's use score on the validation split is at least
        0.25. It is computed from validation data only, after E2 training and before any final-split
        evaluation, and applied to all three environments alike. Environments below the floor are reported with
        the same estimand, labelled exploratory. If none passes, H1 is exploratory and the paper reports the
        boundary (gate B fallback). Zoo use scores are reported for every model and environment (C2,
        descriptive). The floor and the metric were fixed after seeing the zoo pilot (above) but before any e2
        candidate was evaluated beyond the 20/30-step smoke checkpoints.
- [x] text_bandit re-pilot (`llm_repilot_bandit`, 2026-10-14): with tallies the best zoo use score rose from 0.05
      to 0.52 (qwen3-8b; llama3.1-8b 0.19, the rest <= 0.10). S1 and the oracle now pick the same model at every q
      and the zoo H1 effect is ~0 (q50: -0.001, 95 % CI [-0.011, 0.009]), with Cov(U, D) ~ 0: an informative
      null, as the organism's bandit (0.009) and C1 predict. text_bandit stays; the e2 use floor decides H1.
- [x] Selectors, after both re-pilots (2026-10-14):
      - The primary offline selector stays `S1_offline_curve`, as preregistered. `S1_offline_full` is reported as
        a pre-declared sensitivity analysis (`protocol.yaml: primary.h1.sensitivity_offline`, table
        `h1_sensitivity__<pool>`, no Holm). Neither tracks online loss better across environments in the zoo
        (Spearman with the oracle: curve 0.83 / 0.77 / 0.89, full 0.94 / 0.60 / 0.83 in clinic / faultloc /
        text_bandit), and switching after the pilot would choose on the clinic near-tie (0.397 vs 0.400).
      - E5 features: `own_action_drop` removed; `[offline_curve, explore_after_trap, entropy_0]` remain. It is an
        exact linear combination (explore_after_trap + p_explore_0 - 1), and its zoo rank correlation with online
        loss was 0.09 / 0.14 / 0.03, against 0.60 / 0.66 / 0.49 for explore_after_trap. With six zoo models per
        environment this is weak evidence; it is used only to keep a redundant, uninformative feature out of a
        ridge fit on few candidates. The `S5_own_action` selector and H5 are unchanged (H5 tests the e2 pool,
        where post-training is expected to create the drop).
- [x] Set `status: final` and `date_finalized` in protocol.yaml; commit; `icrl llm lock --all`; commit the LOCKs.
