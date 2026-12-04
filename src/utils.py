"""Shared helpers: config loading, logging, seeding, device/dtype handling."""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"


# --------------------------------------------------------------------------- config
def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    return load_yaml(path or DEFAULT_CONFIG)


def load_models_config(path: str | Path | None = None) -> Dict[str, Dict[str, Any]]:
    return load_yaml(path or DEFAULT_MODELS_CONFIG)


def resolve_path(p: str | Path) -> Path:
    """Resolve a path relative to the project root, unless it is already absolute."""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------------------------------------------------------- logging
def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


# ------------------------------------------------------------------------ seeding
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# -------------------------------------------------------------------- device/dtype
def get_device(preference: str = "auto") -> str:
    if preference and preference != "auto":
        return preference
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _hardware_bf16_supported(device: str) -> bool:
    """Return True only when the CUDA GPU has native hardware BF16 (Ampere SM >= 8.0).

    PyTorch >= 2.2 reports ``is_bf16_supported() == True`` on Turing (T4, SM 7.5) via slow
    software emulation; checking compute capability avoids 3-5x slowdowns on T4.
    """
    import torch

    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    idx = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
    major, _minor = torch.cuda.get_device_capability(idx)
    return major >= 8


def resolve_dtype(name: Optional[str], device: str):
    """Map a dtype string from the config to a torch dtype. CPU always uses float32."""
    import torch

    if device == "cpu" or name in (None, "float32", "fp32"):
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if name == "auto":
        return torch.bfloat16 if _hardware_bf16_supported(device) else torch.float16
    if name not in mapping:
        raise ValueError(f"Unknown dtype: {name}")
    dtype = mapping[name]
    if dtype is torch.bfloat16 and device.startswith("cuda") and not _hardware_bf16_supported(device):
        logging.getLogger(__name__).warning(
            "Native hardware bfloat16 not supported on this GPU (SM < 8.0) -> using float16"
        )
        dtype = torch.float16
    return dtype


def cuda_synchronize() -> None:
    """Wait for queued CUDA kernels so wall-clock timing is accurate."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def count_parameters(*modules) -> Optional[int]:
    """Total parameter count of one or more torch modules (ignores None)."""
    total, found = 0, False
    for m in modules:
        if m is None or not hasattr(m, "parameters"):
            continue
        found = True
        total += sum(p.numel() for p in m.parameters())
    return total if found else None


def package_versions(*names: str) -> Dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = "not-installed"
    return out
