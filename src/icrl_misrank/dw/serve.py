"""Serve one candidate with vLLM and run DiscoveryWorld episodes against it (protocol/discoveryworld).

Runs in the vLLM environment. The episodes run in the DiscoveryWorld environment (``--dw-python``) and reach the server
over HTTP, as in the BoxingGym study. Everything after ``--`` goes to ``icrl_misrank.dw.run episodes``. Records server
start-up and episode wall time in ``<out>/timing.jsonl``, with the GPU, the vLLM version and the serving options.

The context length is 16,384 tokens, the largest that every model of the pool accepts (Phi-4's limit). A supplied
history is bounded in characters (``agent.HISTORY_CHARS``), so no prompt can exceed it.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..boxing.serve import GUARDED_TEMPLATES, delete_weights, guarded_template, stop, vllm_command, wait_ready
from ..llm.zoo import find_candidate


def environment() -> dict:
    """The GPU and the vLLM version, for the compute report. Best effort: a missing tool never stops a run."""
    out: dict = {"vllm": None, "gpu": None}
    try:
        from importlib import metadata

        out["vllm"] = metadata.version("vllm")
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            out["gpu"] = r.stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        pass
    return out


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--zoo", default="lean")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dw-python", default=os.environ.get("DW_PYTHON", sys.executable))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--ready-timeout", type=float, default=1800)
    ap.add_argument("--done-marker", default="DONE")
    ap.add_argument("--keep-weights", action="store_true", help="keep the model in the Hugging Face cache after a successful run")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if (out / a.done_marker).exists():
        print(f"{out}/{a.done_marker} exists, nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    c = find_candidate(a.zoo, a.candidate)
    cmd = vllm_command(c, a.port, a.max_model_len)
    if c["name"] in GUARDED_TEMPLATES:
        cmd += ["--chat-template", str(guarded_template(c, out))]
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    with open(out / "vllm_server.log", "a", encoding="utf-8") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_ready(f"http://localhost:{a.port}/v1/models", server, a.ready_timeout)
            t_ready = time.time()
            print(f"server ready after {t_ready - t0:.0f} s", flush=True)
            run = [a.dw_python, "-m", "icrl_misrank.dw.run", "episodes", "--base-url", f"http://localhost:{a.port}/v1",
                   "--model", c["name"], "--candidate", c["name"], "--out", str(out)]
            if c.get("org") == "qwen":
                run.append("--no-think")
            if c.get("system") == "merge":
                run.append("--merge-system")
            src = str(Path(__file__).resolve().parents[2])
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
            res = subprocess.run(run + rest, env=env)
            t_end = time.time()
        finally:
            stop(server, signal.SIGTERM)
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                stop(server, getattr(signal, "SIGKILL", signal.SIGTERM))
    with open(out / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"candidate": c["name"], "model": c["model"], "revision": c.get("revision"),
                             "startup_s": round(t_ready - t0, 1), "episodes_s": round(t_end - t_ready, 1),
                             "returncode": res.returncode, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                             "max_model_len": a.max_model_len, "quantization": c.get("quantization"), "dtype": c.get("dtype", "bfloat16"),
                             **environment()}) + "\n")
    if res.returncode:
        raise SystemExit(res.returncode)          # weights kept, so a rerun does not download them again
    (out / a.done_marker).write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n", encoding="utf-8")
    if not a.keep_weights:
        delete_weights(c["model"])


if __name__ == "__main__":
    main()
