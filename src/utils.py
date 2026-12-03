"""Shared utilities used by every phase: config, seeding, environment info, run folders, logging."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

# Quieter, more predictable Hugging Face behaviour (set before any HF library is imported).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must be set before CUDA starts)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACKED_PACKAGES = [
    "torch", "transformers", "sentence-transformers", "setfit", "datasets",
    "scikit-learn", "numpy", "pandas", "optuna", "matplotlib", "pyyaml",
]


# --------------------------------------------------------------------------- config / paths
def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config (default: configs/config.yaml)."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    """Make config paths relative to the project root, independent of the current directory."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- reproducibility
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> str:
    """cuda > xpu (Intel GPU) > mps > cpu. Set env SETFIT_DEVICE=cpu (etc.) to force a device."""
    forced = os.environ.get("SETFIT_DEVICE")
    if forced:
        return forced
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():  # Intel GPU (PyTorch XPU build)
        return "xpu"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def get_env_info() -> dict:
    """Everything needed to reproduce a run: Python, OS, hardware, library versions."""
    info: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {},
    }
    for pkg in TRACKED_PACKAGES:
        try:
            info["packages"][pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info["packages"][pkg] = None
    try:
        import torch
        info["device"] = get_device()
        info["torch_threads"] = torch.get_num_threads()
        info["torch_cuda_build"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / 1e9, 1)
        elif info["device"] == "xpu":
            info["gpu"] = torch.xpu.get_device_name(0)
    except ImportError:
        info["device"] = None
    return info


def free_memory() -> None:
    """Release GPU memory between runs (tuning trains many models in one process)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
    except ImportError:
        pass


# --------------------------------------------------------------------------- run folders / logging
def save_json(obj, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def make_run_dir(name: str, config: dict) -> Path:
    """Create outputs/<timestamp>_<name>/ holding a copy of the config and the environment info."""
    run_dir = resolve_path(config["paths"]["output_dir"]) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    save_json(get_env_info(), run_dir / "env.json")
    return run_dir


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Logger that writes to the console and (optionally) to a file in the run folder."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
