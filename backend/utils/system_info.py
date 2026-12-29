"""System resource and PyTorch/CUDA hardware inspection helpers."""
from __future__ import annotations

import os
import platform
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover - optional fallback
    psutil = None

try:
    import torch
except ImportError:  # pragma: no cover - handled gracefully when inspecting env
    torch = None


def get_torch_device(preference: str = "auto") -> Any:
    """Select PyTorch device safely, falling back to CPU when CUDA is unavailable."""
    if torch is None:
        raise RuntimeError("PyTorch is not installed.")
    pref = (preference or "auto").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_system_info() -> dict[str, Any]:
    """Return structured CPU, RAM, disk, Python, PyTorch, and GPU status."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "cpu_percent": None,
        "ram_total_gb": None,
        "ram_used_gb": None,
        "ram_available_gb": None,
        "ram_percent": None,
        "pytorch_available": torch is not None,
        "pytorch_version": torch.__version__ if torch is not None else None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": "CPU",
        "device_type": "cpu",
        "gpu_count": 0,
        "gpu_memory_total_gb": None,
    }

    if psutil is not None:
        try:
            info["cpu_percent"] = round(psutil.cpu_percent(interval=0.05), 1)
            mem = psutil.virtual_memory()
            gb = 1024 ** 3
            info["ram_total_gb"] = round(mem.total / gb, 2)
            info["ram_used_gb"] = round(mem.used / gb, 2)
            info["ram_available_gb"] = round(mem.available / gb, 2)
            info["ram_percent"] = round(mem.percent, 1)
        except Exception:
            pass

    if torch is not None and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["cuda_version"] = torch.version.cuda
            info["device_type"] = "cuda"
            info["device_name"] = props.name
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_memory_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
        except Exception:
            info["cuda_available"] = False
            info["device_type"] = "cpu"
            info["device_name"] = "CPU"
    else:
        cpu_label = platform.processor() or f"{info['cpu_count']}-core CPU"
        info["device_name"] = cpu_label

    return info
