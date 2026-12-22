# When Offline Evaluation Picks the Wrong In-Context Agent

Reproduce the workshop paper’s analyses from saved task outcomes on CPU. The repository includes the evaluation data, analysis code and study protocols. The GPU workflow for DPT training, LLM fine-tuning and evaluation is omitted, along with model checkpoints.

## Reproduce

From the repository root with Python 3.11 and [uv](https://docs.astral.sh/uv/), run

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

With an activated Python 3.11 environment, `python -m pip install -r requirements.txt` followed by `python reproduce.py` also works.

## Data and checks

[Data](data.zip) includes per-task outputs, task manifests, frozen picks and three DPT summary tables used in the plots. The [independent DPT check](analysis/verify_h1.py) recomputes the selection gaps directly from task outcomes. The fine-tuned pool combines the original seeds 0–2 and [extension](protocol/icml/e2_ext/) seeds 3–5.

[Protocols](protocol/) record the study designs and deviations. The [logger scorer](scripts/logger_prospective.py) is preserved for hash verification. The [analysis scripts](analysis/) use the shared code in [src/](src/).

Numerical checks use relative tolerance `1e-6` and absolute tolerance `1e-9`. The power, adaptive replay and two BoxingGym reference tables use the archived release versions for the pinned numerical environment. PDF checks verify the file headers.

## License

The original code is licensed under the [MIT License](LICENSE). This license excludes the research data, figures and third-party materials.
