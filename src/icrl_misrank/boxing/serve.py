"""Serve one zoo candidate with vLLM and run BoxingGym episodes against it (docs/16).

Runs in the vLLM environment; the episodes run in the BoxingGym environment (``--bg-python``) and reach the
server over HTTP, so the two dependency stacks (vLLM's numpy 2 / PyTorch, BoxingGym's PyMC / numpy < 2) never
share a process::

    python -m icrl_misrank.boxing.serve --candidate qwen3-8b --bg-python /content/bg-venv/bin/python \\
        --out {run_root}/boxing/pilot/qwen3-8b -- --split pilot --tasks 5

Everything after ``--`` goes to ``icrl_misrank.boxing.run``. The candidate's hub id, pinned revision, quantization
and chat options come from the v2 zoo file (``configs/llm/zoo/lean.yaml`` and its revision pins). The server log is
written next to the output, and ``timing.jsonl`` records server start-up and episode wall time (GPU time).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ..llm.zoo import find_candidate


def wait_ready(url: str, proc: subprocess.Popen, timeout: float) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode} before it was ready (see the server log)")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError(f"vLLM not ready after {timeout:.0f} s")


# Chat templates that test ``tools is none`` without a default: vLLM >= 0.32 renders every template at start-up
# without defining ``tools`` (its Anthropic endpoint probe), so ``tools | tojson`` raises and the server never starts.
# Requests pass ``tools=None``, so the guard leaves every rendered prompt byte-identical (zoo DEVIATIONS.md, D3).
TOOLS_GUARD = "{%- if tools is not defined -%}{%- set tools = none -%}{%- endif -%}"
GUARDED_TEMPLATES = {"olmo3-7b-instruct", "olmo3-7b-sft", "olmo3-7b-dpo"}


def guarded_template(c: dict, out: Path) -> Path:
    """The candidate's own chat template at its pinned revision, with ``TOOLS_GUARD`` prepended."""
    from huggingface_hub import hf_hub_download

    src = Path(hf_hub_download(c["model"], "chat_template.jinja", revision=c.get("revision")))
    path = out / "chat_template.guarded.jinja"
    path.write_text(TOOLS_GUARD + src.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def stop(server: subprocess.Popen, sig: int) -> None:
    """Signal the server's process group; it may already have exited (a failed start-up)."""
    try:
        os.killpg(server.pid, sig) if hasattr(os, "killpg") else server.terminate()
    except ProcessLookupError:
        pass


def vllm_command(c: dict, port: int, max_model_len: int) -> list[str]:
    cmd = ["vllm", "serve", c["model"], "--served-model-name", c["name"], "--port", str(port),
           "--dtype", c.get("dtype", "bfloat16"), "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", str(c.get("gpu_memory_utilization", 0.85)), "--seed", "0"]
    if c.get("revision"):
        cmd += ["--revision", c["revision"]]
    if c.get("quantization"):
        cmd += ["--quantization", c["quantization"]]
    return cmd


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--zoo", default="lean")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg-python", default=os.environ.get("BOXING_PYTHON", sys.executable))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--ready-timeout", type=float, default=1800)
    ap.add_argument("--done-marker", default="DONE",
                    help="skip the candidate when <out>/<marker> exists (a later split uses its own marker)")
    ap.add_argument("--keep-weights", action="store_true",
                    help="keep the model in the Hugging Face cache after a successful run (default: delete it; the "
                         "whole zoo is ~200 GB against ~190 GB free on a Colab G4 disk)")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if (out / a.done_marker).exists():
        print(f"{out}/{a.done_marker} exists, nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    c = find_candidate(a.zoo, a.candidate)
    if c.get("style") == "base":
        raise SystemExit(f"{a.candidate} is a base model; BoxingGym needs a chat template")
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
            run = [a.bg_python, "-m", "icrl_misrank.boxing.run", "--base-url", f"http://localhost:{a.port}/v1",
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
    timing = {"candidate": c["name"], "model": c["model"], "revision": c.get("revision"),
              "startup_s": round(t_ready - t0, 1), "episodes_s": round(t_end - t_ready, 1),
              "returncode": res.returncode, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(out / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(timing) + "\n")
    if res.returncode:
        raise SystemExit(res.returncode)          # weights kept, so a rerun does not download them again
    if not a.keep_weights:
        delete_weights(c["model"])


def delete_weights(model_id: str) -> None:
    """Remove one model from the Hugging Face hub cache (weights are re-downloaded per Colab session anyway)."""
    import shutil

    from huggingface_hub.constants import HF_HUB_CACHE

    path = Path(HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--"))
    if path.is_dir():
        # snapshot files can be symlinks into a blob store outside the model folder (seen on Colab: hub/blobs),
        # so delete their targets first, or the weights stay on disk
        freed = 0
        for link in path.rglob("*"):
            if link.is_symlink():
                target = link.resolve()
                if target.is_file() and path not in target.parents:
                    freed += target.stat().st_size
                    target.unlink(missing_ok=True)
        shutil.rmtree(path, ignore_errors=True)
        print(f"deleted {path} (+{freed / 1e9:.1f} GB of linked blobs)", flush=True)


if __name__ == "__main__":
    main()
