"""LLM-agent study (Lean plan, docs/15_lean_plan.md).

The DPT results stay the "model organism" (Section 3 of the paper). This subpackage carries the
same design to post-trained LLM agents on procedurally generated text tasks with exact Bayes
posteriors:

- ``envs``       text environments (structured bandit, rare-disease clinic, fault localisation)
                 with a frequency knob q, a budget T, a plausible-but-uninformative trap action,
                 exact posteriors and coupled observation tables;
- ``render``     transcripts -> prompts (chat template or plain text), single-token option labels;
- ``backends``   choice scoring by next-token log-probabilities (Hugging Face, vLLM, a fake for tests);
- ``agents``     the LLM policy and the exact-Bayes reference policies (info-gain, MAP-confirm, logger);
- ``rollout``    batched online episodes, supplied histories, budget-matched forks;
- ``selectors``  S1-S5 and the online oracle on the shared validation tasks;
- ``evaluate``   one candidate x one environment: selectors, online tests, forks, decomposition;
- ``sft_data`` / ``train_sft`` / ``train_grpo``   the controlled Qwen3-1.7B pool (E2);
- ``mechanism``  belief elicitation, residual-stream probe, steering and prompt-prior tests (E4);
- ``analysis``   selection regret, Kendall tau, expected picks, decomposition, prospective test (E5);
- ``zoo`` / ``stack`` / ``cli``   model zoo, Blackwell stack checks and the ``icrl llm`` commands.
"""
