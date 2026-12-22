# Deviations from the A1 seed-extension protocol and reporting commitment

## E1 (2026-11-17, before the run): exact-Bayes swap extended to seeds 3 to 5

`REPORTING.md` item 4 committed that the swap split (needs model calls) stays on seeds 0 to 2. We now also run the
swap (`decomp`) and its training-prior variant (`decomp_qtrain`) on the stage-B picks, seeds 3 to 5, with the same
code, prompts and locked `test_q50` split (`queues/icml_e2_ext_swap.yaml`,
`notebooks/colab_icml_e2_ext_swap.ipynb`).

- **Reason.** The main text pairs the six-seed Proposition 2 split with the swap, and the swap was the only fine-tuned
  analysis left on three seeds. Six seeds make the two rest on the same data.
- **Decided before** any seed 3 to 5 swap output existed (none on disk or Drive at the time of writing).
- **Reporting.** The workshop paper reports the six-seed swap whatever it shows, including missing evidence at or
  above misread evidence for the `faultloc` offline pick. Seeds 0 to 2 values stay unchanged and recoverable from
  `e2_eval`. The forks stay on seeds 0 to 2.
- **No effect** on any selection test, claim label or the combination statistic.

**Run and outcome (2026-11-17).** `queues/icml_e2_ext_swap.yaml` ran on one NVIDIA L4 (vLLM 0.32.0, bf16, commit
4efa4d8, 0.8 GPU-h), not the RTX PRO 6000 used for the seed 0 to 2 swap and the seed 3 to 5 online runs it reuses;
16 `decomp` and 16 `decomp_qtrain` outputs, identity and `L_oo` checks pass. Six-seed `faultloc` offline pick:
misread 0.21, missing 0.13 (seeds 0 to 2: 0.26, 0.08; seeds 3 to 5: 0.15, 0.18), online pick 0.04 and 0.06. The
offline pick's misread gap over the online pick exceeds its missing gap in five of six seeds. Reported in the
workshop paper as six-seed values, with the caption weakened from "fails through" to "fails mainly through misread
evidence" and the seed 3 to 5 pattern stated in Sec. 5.
