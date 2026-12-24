"""Device / dtype resolution and Apple Silicon (MPS) guardrails.

`configure_mps_env()` must run *before* `torch` is imported, so entry-point scripts call it at the
very top of the module and import torch afterwards. Nothing in this module imports torch at import time.

Smoke check (works on MPS, CUDA or CPU):  uv run python -m src.utils.runtime
"""

from __future__ import annotations

import json
import os
import platform

MPS_WATERMARK_ENV = {
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.0",
}
DTYPE_CHOICES = ("float32", "float16", "bfloat16")


def configure_mps_env(enable: bool = True) -> dict[str, str]:
    """Set the MPS watermark env vars (without overriding values the user exported)."""
    if not enable:
        return {}
    applied = {}
    for key, value in MPS_WATERMARK_ENV.items():
        os.environ.setdefault(key, value)
        applied[key] = os.environ[key]
    return applied


def resolve_device(preferred: str | None = None) -> str:
    """Return `mps` on Apple Silicon, else `cuda`, else `cpu`. Never raises on unavailable backends."""
    import torch

    if preferred and preferred != "auto":
        if preferred == "mps" and not _mps_available(torch):
            print("[runtime] MPS requested but unavailable; falling back to auto-detection.")
        elif preferred == "cuda" and not torch.cuda.is_available():
            print("[runtime] CUDA requested but unavailable; falling back to auto-detection.")
        else:
            return preferred
    if _mps_available(torch):
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _mps_available(torch_module) -> bool:
    backend = getattr(torch_module.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def default_dtype_name() -> str:
    """bfloat16 on CUDA, float32 everywhere else (local MPS stays in float32)."""
    import torch

    return "bfloat16" if torch.cuda.is_available() else "float32"


def default_dtype():
    import torch

    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def resolve_dtype(name: str | None = None):
    """Map a CLI dtype name to a torch dtype; `None`/`auto` selects the default policy."""
    import torch

    if name in (None, "auto"):
        return default_dtype()
    if name not in DTYPE_CHOICES:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {DTYPE_CHOICES}")
    return getattr(torch, name)


def peak_memory_gb(device: str) -> float | None:
    """Best-effort peak accelerator memory (GB) for the compute-budget table."""
    import torch

    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    if device == "mps" and _mps_available(torch):
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def environment_report() -> dict:
    import torch

    device = resolve_device()
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "default_dtype": default_dtype_name(),
        "mps_available": _mps_available(torch),
        "cuda_available": torch.cuda.is_available(),
        "mps_env": {key: os.environ.get(key) for key in MPS_WATERMARK_ENV},
    }
    for pkg in ("transformers", "trl", "peft", "datasets", "accelerate"):
        try:
            report[pkg] = __import__(pkg).__version__
        except ImportError:
            report[pkg] = None
    return report


if __name__ == "__main__":
    configure_mps_env()
    print(json.dumps(environment_report(), indent=2))
