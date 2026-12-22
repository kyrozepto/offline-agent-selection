# Deviations and notes after the lock (LOCK.json, locked 2026-11-16T01:12:35Z, code 8f1560a)

None of these changes `PROTOCOL.md`, `scripts/logger_prospective.py`, `boundary.json` or `predictions.csv`; the
lock check passed before scoring.

1. **Protocol text count (typo, no effect).** Section 4 says 7 of 24 cells are predicted to fail, but its own list and
   the binding `predictions.csv` have 8: `faultloc` x {uniform, greedy} x {curve, full} (4), `clinic` x greedy x
   {curve, full} (2) and `text_bandit` x {uniform, greedy} x full (2). `clinic` greedy full has workshop mean 0.128.
   Scoring uses `predictions.csv`.

2. **Analysis-script option (Section 9.3), mechanical.** Instead of an `--experiments` flag, both scripts select the
   fine-tuned experiments through `ICRL_E2_EXPERIMENTS` (`paper/workshop/scripts/e2_sources.py`, the switch the A1
   reporting already used). With `e2_eval,e2_ext_eval`, `analyze_t1.py` writes `paper/workshop/tables/t1_e2ext/`
   (unchanged behaviour) and `analyze_logger_sweep.py` writes `paper/workshop/tables/logger_sweep_e2ext/`. The
   reference-prior swap in `analyze_logger_sweep.py` needs `decomp_qtrain` files, which exist for seeds 0-2 only, so it
   is skipped in that mode. It is not an input to the scoring.

3. **Acceptance check (Section 9.3), run 2026-11-17 before `score`.** In the default mode (`e2_eval` only), with the
   new sweep files on disk, `analyze_logger_sweep.py` reproduced `per_group.csv`, `summary.csv`, `disagreement.csv`,
   `swap_qtrain.csv` and `swap_qtrain_per_pick.csv` of `paper/workshop/tables/logger_sweep/` byte for byte, and
   `analyze_t1.py` left `paper/workshop/tables/t1/` and `t1_log.txt` unchanged. In the extended mode, every row of
   `t1_e2ext/` that existed before the sweep (uniform logger for seeds 0-5, sweep loggers for seeds 0-2) is unchanged;
   only the sweep-logger rows of seeds 3-5 were added.

4. **Hardware.** The A3 queue ran in one Colab session on one NVIDIA L4 (24 GB; torch 2.13.0+cu130, vLLM 0.32.0, code
   7c9c00b), 2026-11-16 13:13-16:55 UTC, 36/36 jobs ok, 1.39 GPU-hours in the ledger. The workshop sweep (seeds 0-2)
   ran on an RTX PRO 6000. The protocol fixes no hardware; vLLM kernels differ between GPUs at the 1e-3 logprob level.
   Settings (bf16, `gpu_memory_utilization` 0.40, `max_model_len` 4096) come from the locked code.

Results: `RESULTS.md`.
