"""Reproduce the workshop results on CPU in a fresh working directory."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
AOPS = Path("instrument/a4b_aops.csv")


def check(tables, replay):
    count = 0
    for file in sorted((ROOT / "reference").rglob("*")):
        rel = file.relative_to(ROOT / "reference")
        if not file.is_file() or (rel == AOPS and not replay):
            continue
        result = tables / rel
        if file.suffix == ".csv":
            pd.testing.assert_frame_equal(pd.read_csv(file), pd.read_csv(result),
                                          check_exact=False, rtol=1e-6, atol=1e-9, obj=str(rel))
        elif file.suffix == ".json":
            def compare(a, b):
                if isinstance(a, dict):
                    if a.keys() != b.keys():
                        raise ValueError(rel)
                    for key in a:
                        compare(a[key], b[key])
                else:
                    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9, err_msg=str(rel))
            compare(json.loads(file.read_text()), json.loads(result.read_text()))
        elif file.read_text(encoding="utf8") != result.read_text(encoding="utf8"):
            raise ValueError(f"Table differs: {rel}")
        count += 1
    print(f"{count} tables match the paper references.")


def build_diagrams(folder):
    for tex in sorted((ROOT / "diagrams").glob("*.tex")):
        subprocess.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                        "-halt-on-error", str(tex)], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        for suffix in (".aux", ".log"):
            (folder / tex.with_suffix(suffix).name).unlink(missing_ok=True)


def reproduce(work, args):
    for folder in ("analysis", "scripts", "src", "configs", "protocol"):
        shutil.copytree(ROOT / folder, work / folder)
    if args.runs:
        # Isolate generated summaries from the actual experiment directory and exclude weights.
        for name in ("core", "dpt_summary", "zoo", "e2_eval", "e2_ext_eval", "heldout",
                     "logger_sweep", "logger_sweep_dpt", "boxing", "dw", "manifests"):
            dest = work / "manifests" if name == "manifests" else work / "runs" / name
            shutil.copytree(args.runs / name, dest, ignore=shutil.ignore_patterns(
                "*.pt", "*.bin", "*.safetensors", "*.log", "checkpoints", "wandb"))
    else:
        with zipfile.ZipFile(ROOT / "data.zip") as data:
            members = [f for f in data.namelist() if f.startswith("runs/core/")] if args.quick else None
            data.extractall(work, members)
    for run in (work / "runs/core").iterdir():
        shutil.copytree(run / "eval/final", work / "dpt" / run.name)
    for folder in ("tables", "figures", "logs"):
        (work / folder).mkdir()
    env = dict(os.environ, PYTHONPATH=str(work / "src"), ICRL_MANIFESTS_ROOT=str(work / "manifests"), PYTHONIOENCODING="utf8",
               PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(command):
        name, *options = command.split()
        print(command, flush=True)
        script = ["-m", "icrl_misrank.boxing.analysis"] if name == "boxing" else [f"analysis/{name}.py"]
        result = subprocess.run([sys.executable, *script, *options], cwd=work, env=env,
                                stdout=subprocess.PIPE, text=True, encoding="utf8", check=True)
        (work / "logs" / (command.replace(" ", "_").replace("/", "_") + ".txt")).write_text(
            result.stdout, encoding="utf8")
        if name == "verify_dpt":
            print(result.stdout)

    if args.quick:
        run("verify_dpt dpt")
        return
    if args.diagrams:
        build_diagrams(work / "figures")
    with ThreadPoolExecutor(args.jobs) as pool:
        def stage(*commands):
            list(pool.map(run, commands))

        stage("summarize_llm zoo e2_eval e2_ext_eval heldout", "summarize_llm e2_eval e2_ext_eval zoo",
              "boxing test runs/boxing/zoo --allow-uncommitted",
              "verify_dpt dpt --fresh" if args.runs else "verify_dpt dpt", "plot_dpt dpt",
              "discoveryworld", "replication")
        stage("analyze_instrument", "analyze_logger_sweep", "analyze_cost_and_prior --dpt dpt",
              "analyze_decomposition", "analyze_stability", "analyze_prior_and_boxing", "analyze_abstention",
              "make_tables_llm --runs runs --out tables", "make_figures_boxing", "plot_helpers", "make_figures_dw")
        stage("make_table_logger", "analyze_logger_prospective", "analyze_parallel_forms", "make_figures_instrument",
              "plot_llm runs", "make_table_stability", "check_usable_rule",
              "check_usable_rule --seed 7 --csv-name usable_rule_seed7.csv --log-path tables/seed7.txt")
    if args.aops or args.runs:
        run("analyze_aops")
    else:
        shutil.copyfile(ROOT / "reference" / AOPS, work / "tables" / AOPS)
    run("plot_selection")
    for folder in ("tables", "figures", "logs"):
        shutil.copytree(work / folder, OUTPUT / folder, dirs_exist_ok=True)
    if args.runs:
        print("Fresh runs can differ from the archived results. No reference comparison performed.")
    else:
        check(work / "tables", args.aops)
    expected = {"boxing", "dw", "e2_app", "e2_ft", "e2_swap", "instrument", "instrument_app",
                "mechanism", "online_check", "online_cost", "scatter", "teaser", "trace"}
    for name in expected:
        if not (work / "figures" / f"fig_{name}.pdf").read_bytes().startswith(b"%PDF"):
            raise ValueError(f"Invalid PDF for {name}")
    print(f"{len(expected)} plots written to {OUTPUT / 'figures'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="analyze a complete new GPU run, including A-OPS")
    parser.add_argument("--diagrams", action="store_true", help="also compile four diagrams with pdfLaTeX")
    parser.add_argument("--quick", action="store_true", help="only check Dark Room and bandit")
    parser.add_argument("--aops", action="store_true", help="replay A-OPS instead of using its saved table")
    parser.add_argument("--jobs", type=int, default=4, help="number of concurrent analyses")
    args = parser.parse_args()
    if args.quick and (args.aops or args.diagrams or args.runs):
        parser.error("--quick runs only the independent DPT check")
    if args.runs:
        OUTPUT = args.runs.resolve() / "results"
    with tempfile.TemporaryDirectory() as tmp:
        reproduce(Path(tmp), args)
