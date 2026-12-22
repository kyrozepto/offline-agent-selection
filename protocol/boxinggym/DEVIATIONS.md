# Deviations from the locked BoxingGym zoo protocol (ZOO_PROTOCOL.md, lock 153e9db08bf0)

## D1 (2026-10-23): pooled validation+test error means printed for qwen3-8b and llama3.1-8b

**What happened.** At the lock commit, `run.py` printed its `summary.json` at the end of each model's run and wrote
`summary.json` (all splits pooled) and `summary_test.json` with `error_mean` and `error_median` per environment and
mode. For qwen3-8b, the first model, the pooled (30 validation + 30 test tasks) raw means and medians per
environment and mode appeared in the job log and were seen by the author before `eligibility.json` existed. This
breaks Section 3 ("no test statistic is computed or looked at" before eligibility).

The second model, llama3.1-8b, had started before the Colab checkout was pulled, so it ran the same code and its
pooled means were seen too.

**Extent.** Two candidates (qwen3-8b, llama3.1-8b), raw-scale aggregates pooled with validation, no per-task
values, no swap, no primary metric. An informal two-model comparison of raw pooled means was possible, but not the
preregistered quantities (log ratios to the swap, test-only, selection by validation, 12-model ranking). Every
analysis decision is already mechanical under the lock (eligibility rule, selectors, tests), so nothing seen can
change a choice.

**Fix.** `run.py` (commit after the lock): with several splits it prints no summary, writes no pooled
`summary.json`, and keeps error fields only in the first (validation) split's summary. The analysis never reads the
summary files. The `summary.json` and `summary_test.json` files of these two models are left in place, unread, and
excluded from every analysis. `scripts/boxing_lock.py check` now reports `run.py` as changed since the lock, which
this entry explains. From qwen3-14b on, models ran with the fix (confirmed: its log ends with "summaries written ... error
fields only for valid" and it has no pooled summary.json).

## D2 (2026-10-23): episodes that overflow the context are scored, not dropped

**What happened.** phi4 writes 3.6k-7.4k completion tokens per episode (qwen3-8b ~1.5k) and two of its online
death-process validation episodes (seeds 1016, 1018) failed with "maximum context length is 8192 tokens": its own
history outgrew the locked context. At temperature 0 a retry overflows again. Under the lock such an episode stays
an error, the job never completes, and Section 5's completeness rule would drop the whole candidate. The protocol
did not anticipate this case: Section 10 covers infrastructure failures, and an overflow is the model's behaviour.

**Rule (decided before any phi4 error, score or answer value was read; only format fields and error messages were
seen).** An episode that overflows the locked context is final (`status: context_overflow`, not retried) and counts
as complete. All its answers count as unparsed, so each takes the swap's zero-data (prior) error, the locked
Section 4 rule for unparsed answers. Its misread/missing terms are undefined (no own data recorded) and left out of
those means. Overflow episodes do not enter the format-gate rates. The rule applies to every candidate.

**Reporting.** D2 is the primary analysis. The locked rule is reported as a sensitivity analysis
(`analysis.py --strict-overflow`: any candidate with an overflow episode is excluded; `eligibility_strict.json`,
`analysis_strict/`). Both eligibility files are committed before any test statistic.

**Code.** `run.py` marks the overflow as final and counts it as done. `analysis.py` scores it as above and implements
the strict variant (test `test_context_overflow_scores_the_swap_prior_and_strict_mode_excludes`). The phi4 job that
was running when this was decided used the old code: it ends as failed, and its next run retries the two episodes
once, records them as overflow and completes.

## D3 (2026-10-24): OLMo 3 chat templates guarded so vLLM 0.32 can start

**What happened.** The notebook installs `vllm>=0.10.2`, which resolved to vLLM 0.32.0. At start-up its Anthropic
endpoint renders the chat template without defining `tools`. The OLMo 3 templates test `tools is none`, which is
false for an undefined variable, and then call `tools | tojson`, which raises. All three OLMo 3 candidates
(instruct, SFT, DPO) failed before serving a request (vLLM log: `TypeError: Object of type Undefined is not JSON
serializable`). No episode ran. This is an infrastructure failure (Section 10): rerun.

**Fix.** `serve.py` passes `--chat-template` with each model's own template at its pinned revision, prefixed by
`{%- if tools is not defined -%}{%- set tools = none -%}{%- endif -%}`. Requests pass `tools=None`, so the rendered
prompt is byte-identical to the original template's. Checked by rendering both templates for the harness's message
shapes (system + user, multi-turn, with and without the generation prompt) for all three revisions. The guarded
template is written next to each candidate's episodes. Same model, revision, prompts, engine and settings as the
rest of the zoo.

**D2 outcome (2026-10-24).** On the rerun, phi4's two overflowing episodes completed normally (vLLM's batched greedy
decoding is not bit-identical across sessions), so phi4 has 1,440 ok episodes and D2 does not apply to it. D2
applies to three olmo3-7b-sft validation episodes, and olmo3-7b-sft fails the format gate (valid designs 0.72), so
the primary and strict analyses have the same candidate set.

**run.py summary bug (2026-10-24, no effect on data).** On a rerun, `summarize` also read serve.py's `timing.jsonl`
and raised `KeyError: 'seed'` after every episode was written, so phi4's job ended without `DONE`. All its episodes
and its format gate (`format_gate.json`, pass) are on Drive. Fixed by skipping `timing.jsonl`. The analysis does not
read `DONE`.

## D4 (2026-10-24): a second test block, pooled into the primary analysis

**Timing.** Written after all validation and test-block-1 episodes were collected and before any test statistic was
computed. The only test values ever seen are the D1 pooled raw means of two candidates. Validation results had been
looked at (allowed, Section 6), eligibility was not yet computed, and the test stage had not been run.

**Why.** Section 6 of the paper found power is the weak point at this scale (30 test tasks per environment; the
validation intervals of the selection gap were wide). The remaining G4 quota (~4 h) covers a second block for every
included candidate. Block 2 is also blind from the start, which D1 could not restore for block 1.

**Design.** Split `test2`, seeds 2030 to 2059 (30 tasks per environment, disjoint from validation 1000-1029, test
2000-2029 and every other split), same 6 environments, 4 modes and settings, run for the 10 candidates that passed
the format gate on validation (queues/boxing_zoo_test2.yaml, cheapest first). No format gate on test2 (Section 5
decides on validation only). Excluded candidates are not run.

**Analysis.**
- Primary: Z1 to Z3, B4 to B6 and the decomposition on the **pooled** test tasks (blocks 1 + 2, 60 per environment),
  with the validation picks, eligibility and every other rule unchanged. Paired tests and bootstraps then run over
  60 tasks.
- Fallback, fixed now: if any included candidate does not complete test2 (budget stop, failure), the primary
  analysis is block 1 alone, and block 2 is reported descriptively for the candidates that completed it.
- Secondary: each block alone (`analysis.py test --test-split test` and `--test-split test2`). Block 2 alone is the
  fully blind replication.

**Code.** `envs.SPLIT_BASE["test2"] = 2030` and `envs.BLIND_SPLITS` (no test error value is printed or written in
summaries, whatever the number of splits); `serve.py --done-marker`; `analysis.py` pools test splits by this rule
(`primary_test_splits`, tested). The first-run `summary.json` printout path only applies to unblinded splits.

## D5 (2026-10-24): two test tasks whose rebuild differs from Colab in the last float bit

**What happened.** The exact swap rebuilds each task from its seed and checks the episode's fingerprint, a hash of
the question text and `str(answer)`. For two block-2 tasks (dugongs seed 2046, location finding seed 2041) the
Windows rebuild gave a different hash in every candidate and mode (80 episodes). All 10 candidates had the same
fingerprint and the same true answers for these tasks on Colab, so the candidates saw one identical task. On Windows
the questions are identical and the true answers differ from the episodes' by at most 3.6e-15 absolute, 4.9e-16
relative (one ulp): PyTensor runs in Python mode on Windows and compiled C on Linux.

**Rule.** The swap accepts a rebuild whose questions match the episode's (when recorded) and whose true answers all
agree within 1e-9 relative, and marks it `rebuild: float_ulp` (`scripts/boxing_swap.py same_task`). The swap's errors
are always scored against the episode's own true answers. Every other swap line is unchanged (`rebuild: exact`).

**Disclosure.** The first run of the primary test stage was computed before this fix, with these two tasks missing
(dugongs and location finding at 59 pooled test tasks). The reported results include them (60 tasks), as the
protocol's task counts require. The rule is mechanical and does not depend on outcomes.

## Note (2026-10-24, after the zoo analysis was complete): code shared with the replication

`src/icrl_misrank/boxing/envs.py` gained a `replication` split (seeds 5000+, blind) and `scripts/boxing_swap.py` a
`--modes` filter, for the separately locked replication (`REPLICATION_PROTOCOL.md`). Existing splits, seeds and
swaps are unchanged, so no zoo result changes; `scripts/boxing_lock.py check` now lists `envs.py` as changed since the
zoo lock for this reason.
