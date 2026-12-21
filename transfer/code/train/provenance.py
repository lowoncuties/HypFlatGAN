"""What a run records about its code, environment, data and device."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
# Directories and file patterns that make up the code identity of a run (documents are not part of it).
SOURCES = {"models": ("*.py",), "train": ("*.py",), "validation": ("*.py",), "tests_torch": ("*.py",), "configs": ("*.yaml",),
           "queue": ("*.sh", "*.txt"), "env": ("*.in", "*.sh")}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: str | Path, patterns: tuple[str, ...] = ("*.py",)) -> str:
    """SHA-256 of the sorted ``sha256  relative/path`` lines of the files under ``root`` matching ``patterns``."""

    root = Path(root)
    files = sorted({path for pattern in patterns for path in root.rglob(pattern) if "__pycache__" not in path.parts})
    lines = [f"{sha256_file(path)}  {path.relative_to(root).as_posix()}" for path in files]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def code_version() -> dict[str, object]:
    """Commit and source hash of the study code; ``CODE_VERSION.json`` of a deployed snapshot wins."""

    deployed = CODE_ROOT / "CODE_VERSION.json"
    recorded = json.loads(deployed.read_text()) if deployed.is_file() else {}
    sources = {name: tree_sha256(CODE_ROOT / name, patterns) for name, patterns in SOURCES.items() if (CODE_ROOT / name).is_dir()}
    combined = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    commit = recorded.get("commit")
    if commit is None:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return {"commit": commit, "source_sha256": combined, "source_sha256_by_directory": sources,
            "recorded_source_sha256": recorded.get("source_sha256"),
            "matches_recorded": recorded.get("source_sha256") in (None, combined)}


def hyptorch_version() -> dict[str, object]:
    import hyptorch

    package = Path(hyptorch.__file__).resolve().parent
    recorded_path = package.parents[1] / "HYPTORCH_VERSION.json"
    recorded = json.loads(recorded_path.read_text()) if recorded_path.is_file() else {}
    return {"version": getattr(hyptorch, "__version__", None), "path": str(package), "source_sha256": tree_sha256(package),
            "base_commit": recorded.get("base_commit"), "branch": recorded.get("branch"),
            "recorded_source_sha256": recorded.get("source_sha256")}


def environment() -> dict[str, object]:
    lock = os.environ.get("WCH_ENV_LOCK")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "lock_file": lock,
        "lock_sha256": sha256_file(lock) if lock and Path(lock).is_file() else None,
        "hostname": platform.node(),
    }


def device_record(device: torch.device) -> dict[str, object]:
    if device.type != "cuda":
        return {"type": device.type, "name": platform.processor() or "cpu"}
    index = device.index if device.index is not None else torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    return {"type": "cuda", "name": properties.name, "total_memory_bytes": int(properties.total_memory),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def set_determinism() -> dict[str, object]:
    """Deterministic settings that do not change the method; returns what was set.

    TF32 is switched off: PyTorch enables it for cuDNN convolutions by default on RTX 30/40 and A-series cards,
    which lowers the precision of every convolution; the first study ran in full float32.
    """

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cudnn_allow_tf32": False,
        "matmul_allow_tf32": False,
        "float32_matmul_precision": "highest",
        "use_deterministic_algorithms": "warn_only",
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "mixed_precision": False,
    }
