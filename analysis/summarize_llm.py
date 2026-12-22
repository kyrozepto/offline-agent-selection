"""Rebuild one set of LLM summaries using the frozen held-out rule."""
import sys
from pathlib import Path

from icrl_misrank.llm.analysis import run_analysis
from icrl_misrank.utils.hashing import sha256_json
from icrl_misrank.utils.io import read_json

experiments = sys.argv[1:]
rule = Path("protocol/llm/e5_rule.json")
if sha256_json(read_json(rule)) != read_json(rule.with_name("E5_LOCK.json"))["rule_sha256"]:
    raise SystemExit("Held-out rule differs from its lock")
out = Path("runs/llm_analysis") / "-".join(experiments) / "final"
run_analysis("runs", experiments, "final", out, rule)
