"""Device selection and numeric precision helpers."""
from __future__ import annotations

import contextlib

import torch


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def configure_backends(allow_tf32: bool = True) -> None:
    """TF32 matmuls are a free speed-up on Ampere+ (incl. Blackwell); no effect on T4."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32


def autocast(device: torch.device, precision: str):
    """Autocast context for 'fp32' (none), 'bf16' (Ampere+/Blackwell) or 'fp16' (T4)."""
    if precision == "fp32" or device.type != "cuda":
        return contextlib.nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError(f"Unknown precision {precision!r}")


def resolve_precision(precision: str, device: torch.device) -> str:
    """'auto' picks bf16 where supported, else fp32 (fp16 needs loss scaling and is opt-in)."""
    if precision != "auto":
        return precision
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        major, _ = torch.cuda.get_device_capability(device)
        return "bf16" if major >= 8 else "fp32"
    return "fp32"


def peak_memory_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**30
    return float("nan")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
