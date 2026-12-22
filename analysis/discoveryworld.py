"""Recompute DiscoveryWorld results from the frozen validation picks."""
import json
from pathlib import Path

from icrl_misrank.dw.analysis import read_lock, test

root = Path("runs/dw/main")
picks = json.loads((root / "picks.json").read_text(encoding="utf8"))
test(root, picks, read_lock())

out = Path("tables/discoveryworld")
out.mkdir(exist_ok=True)
for table in ("test_results", "test_secondary", "candidates", "compute", "instruments"):
    path = root / f"{table}.csv"
    (out / path.name).write_bytes(path.read_bytes())
