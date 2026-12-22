# Run the paper experiments

Run from the repository root on Linux with Git, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. The paper used a 96 GB RTX PRO 6000. Allow several hundred GB for model downloads, checkpoints and results. Set `HF_TOKEN` in your environment with read access to the gated Gemma and Llama models.

```sh
python gpu/run.py all --plan  # preview commands without installing or downloading models
bash gpu/setup.sh
.gpu/bin/python gpu/run.py smoke
.gpu/bin/python gpu/run.py all --runs runs
```

Setup creates separate environments for training and serving, BoxingGym and DiscoveryWorld. The smoke test trains tiny DPT models on CPU and exercises the text tasks with a simulated model. It does not test CUDA or model access.

To run one stage, replace `all` with its name. Use the same output directory across stages.

| Stage | Work |
| --- | --- |
| `dpt` | Train six Dark Room and bandit configurations across five seeds and evaluate selection. |
| `open-models` | Evaluate 15 models and the held-out comparisons. |
| `finetune` | Train three SFT recipes and one GRPO recipe across six seeds. Evaluate 72 checkpoints and vary the logging policy. |
| `boxinggym` | Run the model pool, second test split and confirmatory replication. |
| `discoveryworld` | Generate logger trajectories, evaluate four models and freeze selections. |

After all stages, rebuild tables and plots in `runs/results/` using the analysis environment.

```sh
uv run --no-project --python 3.11 --with-requirements requirements.txt python reproduce.py --runs runs
```

This includes all 100 A-OPS task orders. Fresh training and GPU inference can change outcomes, so this mode skips numerical comparison with the archive. Use the [CPU workflow](../README.md) to check the published numbers.
