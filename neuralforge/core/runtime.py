"""Reproducibility and hardware selection utilities."""

from __future__ import annotations

import random

import numpy as np
import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve auto/cpu/cuda without ever requiring an NVIDIA device."""
    key = requested.strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key == "cpu":
        return torch.device("cpu")
    if key == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available to PyTorch")
        return torch.device("cuda")
    if key.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available to PyTorch")
        device = torch.device(key)
        if device.index is None or device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is out of range: {key}")
        return device
    raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA random generators."""
    if seed < 0:
        raise ValueError("seed cannot be negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
