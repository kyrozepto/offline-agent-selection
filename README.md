# [AAAI 2027 Workshop] When Offline Evaluation Picks the Wrong In-Context Agent

![Offline evaluation ranks agents using a fixed history. Online, agents collect their own evidence, which can reverse the ranking.](docs/static/key_idea.png)

**Bahiskara Ananda Arryanto**<br>
AAAI-27 Workshop on Effective and Efficient Evaluation for AI Scientists

We study why an agent that ranks first on recorded interactions can fall behind when it has to gather its own evidence. This repository includes the official training and evaluation code and the saved task outcomes needed to reproduce the results.

<a href='https://arxiv.org/abs/2612.45616'><img src='https://img.shields.io/badge/arXiv-2612.45616-b31b1b' alt='arXiv:2612.45616'></a>
<a href='https://kyrozepto.github.io/offline-agent-selection/'><img src='https://img.shields.io/badge/Project_Page-Website-green' alt='Project page'></a>
<a href='https://eval-ai-scientists.github.io/aaai27/'><img src='https://img.shields.io/badge/AAAI--27-Workshop-blue' alt='AAAI-27 workshop'></a>

[Reproduce on CPU](#reproduce-on-cpu) · [Run on GPU](gpu/README.md) · [Citation](#citation)

## Reproduce on CPU

To rebuild the results from saved task outcomes, run this command from the repository root with [uv](https://docs.astral.sh/uv/).

```sh
uv run --no-project --python 3.11 --with-requirements requirements.txt python reproduce.py
```

The default run checks **57 tables** against [reference/](reference/) and writes **13 plots** to `output/figures/`. Find the regenerated tables in `output/tables/` and the analysis logs in `output/logs/`. Each run starts with a fresh temporary directory.

| Append to the command | Effect |
| --- | --- |
| `--quick` | Independently check Dark Room and bandit in seconds. At a 50% rare-task share the online gaps are 0.5080 and 0.0086. |
| `--aops` | Replay all 100 A-OPS task orders and check the 58th table. The default uses the saved [A-OPS results](reference/instrument/a4b_aops.csv) for the cost plot. |
| `--diagrams` | Compile the four [TikZ diagrams](diagrams/) with pdfLaTeX. Combine with `--aops` to rebuild all plots and diagrams. |
| `--jobs 1` | Run analyses sequentially to reduce memory use. The default is four workers. |

## Run on GPU

Follow the [GPU guide](gpu/README.md) to train and evaluate the agents from scratch. The scripts download or train model weights locally.

## Data and checks

[Data](data.zip) includes per-task outputs, task manifests, frozen picks and three DPT summary tables used in the plots. The [independent DPT check](analysis/verify_dpt.py) recomputes the selection gaps directly from task outcomes. The fine-tuned pool combines the original seeds 0–2 and [extension](protocol/seed_extension/) seeds 3–5.

[Protocols](protocol/) record the study designs and deviations. The [logger scorer](scripts/logger_prospective.py) is preserved for hash verification. The [analysis scripts](analysis/) use the shared code in [src/](src/).

Numerical checks use relative tolerance `1e-6` and absolute tolerance `1e-9`. The power, adaptive replay and two BoxingGym reference tables use the archived release versions for the pinned numerical environment. PDF checks verify the file headers.

The [Table 3 script](analysis/adaptive_intervals.py) recomputes the paper's adaptive selection means and 95% intervals from the saved replays and checks all 12 entries. Run it separately with `uv run --no-project --python 3.11 --with-requirements requirements.txt python analysis/adaptive_intervals.py`.

## Citation

```bibtex
@misc{arryanto2026offline,
  title         = {When Offline Evaluation Picks the Wrong In-Context Agent},
  author        = {Arryanto, Bahiskara Ananda},
  year          = {2026},
  eprint        = {2612.45616},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.45616},
  note          = {Accepted to the AAAI-27 Workshop on Effective and Efficient Evaluation for AI Scientists}
}
```

## License

The original code is licensed under the [MIT License](LICENSE). This license excludes the research data, figures and third-party materials.
