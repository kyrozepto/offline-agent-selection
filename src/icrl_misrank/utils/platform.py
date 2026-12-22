"""Resolve local paths and record the compute environment."""
from __future__ import annotations

import os
import platform as _platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def detect_platform() -> str:
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ or Path("/content").is_dir() and Path("/opt/google").exists():
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").is_dir():
        return "kaggle"
    return "local"


def default_run_root() -> Path:
    env = os.environ.get("ICRL_RUN_ROOT")
    if env:
        return Path(env)
    return REPO_ROOT / "runs"


def default_data_root() -> Path:
    env = os.environ.get("ICRL_DATA_ROOT")
    if env:
        return Path(env)
    plat = detect_platform()
    if plat == "colab":
        return Path("/content/icrl-data")  # local disk: fast, regenerable, verified by hash
    if plat == "kaggle":
        return Path("/tmp/icrl-data")  # regenerable, verified by hash; keeps /kaggle/working small
    return REPO_ROOT / "data_cache"


def manifests_root() -> Path:
    return Path(os.environ.get("ICRL_MANIFESTS_ROOT", REPO_ROOT / "manifests"))


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        commit = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "") if commit else "unknown"
    except Exception:
        return "unknown"


def gpu_info() -> dict:
    info: dict = {"cuda_available": False}
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            names, caps, mems = [], [], []
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                names.append(prop.name)
                caps.append(f"{prop.major}.{prop.minor}")
                mems.append(round(prop.total_memory / 2**30, 1))
            info["gpu_names"] = names
            info["gpu_capability"] = caps
            info["gpu_memory_gb"] = mems
            info["arch_list"] = torch.cuda.get_arch_list()
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except ImportError:
        info["torch"] = None
    return info


def environment_info() -> dict:
    import numpy

    return {
        "platform": detect_platform(),
        "python": _platform.python_version(),
        "machine": _platform.machine(),
        "numpy": numpy.__version__,
        "git_commit": git_commit(),
        **gpu_info(),
    }


def get_secret(name: str) -> str | None:
    """Read a secret from the environment, Colab ``userdata`` or Kaggle secrets."""
    if os.environ.get(name):
        return os.environ[name]
    plat = detect_platform()
    try:
        if plat == "colab":
            from google.colab import userdata  # type: ignore

            return userdata.get(name)
        if plat == "kaggle":
            from kaggle_secrets import UserSecretsClient  # type: ignore

            return UserSecretsClient().get_secret(name)
    except Exception:
        return None
    return None


def bootstrap_wandb() -> bool:
    """Export ``WANDB_API_KEY`` from platform secrets if available."""
    key = get_secret("WANDB_API_KEY")
    if key:
        os.environ["WANDB_API_KEY"] = key
        return True
    return False
