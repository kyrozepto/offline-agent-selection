# Deviations from preregistration v2 (LLM study)

Record every change made after `icrl llm lock --all` (date, what changed, why, which results it can affect,
and whether `--allow-protocol-change` was used). Changes before the lock are documented in PROTOCOL.md
section 9 instead.

## D1 - 2026-10-17: E1 zoo drops the thinking models and the 32B probe

- **What changed.** `qwen3-4b-think`, `qwen3-8b-think` and `qwen3-32b-fp8` are removed from the E1 zoo
  (`queues/llm_zoo.yaml`, both the format and the eval matrices). PROTOCOL.md C2 listed "2 thinking, one 32B
  probe"; the reported zoo is the 12 models <= 14B plus the OLMo 3 stages that pass the format rule.
  `olmo3-7b-base` is unchanged in substance: it was excluded by the preregistered format rule (median label
  mass 0.53 / 0.44 / 0.28 in clinic / text_bandit / faultloc, `llm_checks/olmo3-7b-base.json`). Its format
  check stays in the queue as the exclusion record; its eval job, which refuses test evaluation by design, is
  removed so a rerun of the queue does not block `analyze`.
  For the same reason `olmo3-7b-base` is removed from the E5 `unseen-env` matrix (`queues/llm_e5.yaml`).
- **Why.** Compute. Thinking-mode decoding is slow on one GPU; the `qwen3-4b-think` run was interrupted after
  534 s with no environment completed. The 32B FP8 probe was dropped for the same budget reason.
- **Decided before results.** None of the three produced any evaluation output (no `DONE_final_valid-test`;
  the partial `qwen3-4b-think/text_bandit/final/meta.json` was moved to `zoo_excluded/` so the analysis does
  not pick it up). `qwen3-8b-think` and `qwen3-32b-fp8` never ran their format check.
- **Which results it can affect.** C2 only (descriptive zoo: the size curve now ends at 14B and there is no
  thinking-vs-non-thinking contrast). C4 zoo fork models and the E5 fit pool (e2 + zoo validation) lose no
  candidate that had data. H1 (e2 pool, confirmatory) is unaffected.
- **`--allow-protocol-change`.** Not used; no locked file changed.

## A1 - 2026-11-05: exploratory logger sweep, reference-prior swap, executed halving

- **What changed.** Nothing in the locked protocol. New exploratory runs under `protocol/llm/LOGGER_SWEEP_PROTOCOL.md`,
  committed before they ran. They answer review points W4, W5 and W6 and do not replace any preregistered result.
- **Final splits.** Only the `decomp_qtrain` job reads a final split (`test_q50`, ledgered as `<candidate>/decomp_qtrain`).
- **Locks.** `protocol/llm/protocol.yaml` and the manifests are unchanged; `--allow-protocol-change` is not used.
- **Sweep controls (checked 2026-11-09, before any non-baseline logger result was read).** Tolerance 1e-3 per task
  (`LOGGER_SWEEP_PROTOCOL.md` section 1). Dark Room `search` on `dpt` seed 0, three checkpoints: 0 of 3000 tasks over
  tolerance, maximum difference 0. `uniform` on `sft_infogain__s0-c1.00`, against `e2_eval` `valid.csv.gz`, `offline_curve`:
  faultloc 0 of 150 tasks over, maximum difference 0; clinic 99 of 150 over, maximum 0.038, mean score shift -0.0004;
  text_bandit 89 of 150 over, maximum 0.022, mean score shift +0.0002. `offline_full`: clinic 78 of 150 over, maximum 0.071,
  mean shift -0.0017; text_bandit 54 of 150 over, maximum 0.031, mean shift +0.0009.
- **Consequence, by the protocol's fixed rule.** The LLM control fails in clinic and text_bandit, so the shift is reported
  and logger comparisons in those two environments stay within the sweep (`infogain`, `greedy`, `mix`), since `uniform` was
  rerun only on the control checkpoint. Faultloc and Dark Room comparisons with the current logger stand. The cause of the
  shift was not diagnosed; `meta.json` does not record the vLLM version of either run.
