"""Environment and repository-state capture for every experiment run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive

PACKAGE_NAMES = (
    "hyperbolic-gan-experiments",
    "hyperjax",
    "jax",
    "jaxlib",
    "mpmath",
    "numpy",
    "optax",
    "pandas",
    "Pillow",
    "pyarrow",
    "pydantic",
    "PyYAML",
    "scipy",
)

_TREE_EXCLUDES = {
    ".git",
    ".local",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "data/raw",
    "data/interim",
    "data/processed",
    "runs",
    "results/raw",
}


def _command(args: list[str], cwd: Path) -> tuple[int, str]:
    completed = subprocess.run(
        args,
        cwd=cwd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return completed.returncode, completed.stdout.strip()


def _included(relative: Path) -> bool:
    text = relative.as_posix()
    if relative.suffix in {".pyc", ".pyo"}:
        return False
    if any(
        part in {"__pycache__", ".pytest_cache", ".ruff_cache"}
        for part in relative.parts
    ):
        return False
    return not any(
        text == item or text.startswith(f"{item}/") for item in _TREE_EXCLUDES
    )


def source_tree_hash(root: str | Path, include: tuple[str, ...] | None = None) -> str:
    """Hash relative names plus bytes, including untracked source files."""

    base = Path(root).resolve()
    candidates: list[Path] = []
    if include is None:
        candidates = [path for path in base.rglob("*") if path.is_file()]
    else:
        for name in include:
            path = base / name
            if path.is_file():
                candidates.append(path)
            elif path.is_dir():
                candidates.extend(
                    candidate for candidate in path.rglob("*") if candidate.is_file()
                )
    digest = hashlib.sha256(b"hypergan-source-tree-v1\0")
    for path in sorted(
        set(candidates), key=lambda item: item.relative_to(base).as_posix()
    ):
        relative = path.relative_to(base)
        if not _included(relative):
            continue
        path_bytes = relative.as_posix().encode("utf-8")
        digest.update(len(path_bytes).to_bytes(8, "big"))
        digest.update(path_bytes)
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def collect_git_state(
    root: str | Path, *, source_include: tuple[str, ...] | None = None
) -> dict[str, Any]:
    base = Path(root).resolve()
    inside_code, inside = _command(["git", "rev-parse", "--is-inside-work-tree"], base)
    if inside_code != 0 or inside != "true":
        return {
            "root": str(base),
            "is_git_repository": False,
            "commit": None,
            "dirty": True,
            "status": [],
            "source_tree_hash": source_tree_hash(base, source_include),
        }
    commit_code, commit = _command(["git", "rev-parse", "HEAD"], base)
    status_code, status = _command(
        ["git", "status", "--porcelain", "--untracked-files=all"], base
    )
    if status_code != 0:
        raise RuntimeError(f"git status failed for {base}: {status}")
    return {
        "root": str(base),
        "is_git_repository": True,
        "commit": commit if commit_code == 0 else None,
        "dirty": bool(status),
        "status": status.splitlines() if status else [],
        "source_tree_hash": source_tree_hash(base, source_include),
    }


def collect_environment(lock_path: str | Path | None = None) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for package in PACKAGE_NAMES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    devices = [
        {
            "id": device.id,
            "platform": device.platform,
            "device_kind": getattr(device, "device_kind", None),
        }
        for device in jax.devices()
    ]
    lock = Path(lock_path).resolve() if lock_path is not None else None
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "packages": packages,
        "os": platform.system(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "jax_backend": jax.default_backend(),
        "jax_x64_enabled": bool(jax.config.read("jax_enable_x64")),
        "jax_devices": devices,
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "jax_compilation_cache_dir": os.environ.get("JAX_COMPILATION_CACHE_DIR"),
        "jax_persistent_cache_min_compile_time_secs": os.environ.get(
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hostname_class": socket.gethostname().split(".", maxsplit=1)[0][:3]
        + "-redacted",
        "package_lock_hash": sha256_file(lock)
        if lock is not None and lock.is_file()
        else None,
    }


def collect_full_git_state(
    experiment_root: str | Path, hyperjax_root: str | Path
) -> dict[str, Any]:
    return {
        "experiment": collect_git_state(
            experiment_root,
            source_include=(
                "src",
                "configs",
                "scripts",
                "tests",
                "pyproject.toml",
                "uv.lock",
                "EXPERIMENT_PROTOCOL.md",
            ),
        ),
        "hyperjax": collect_git_state(
            hyperjax_root,
            source_include=("src", "pyproject.toml", "uv.lock"),
        ),
    }


def environment_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    args = parser.parse_args()
    report = collect_environment(args.lock)
    write_json_exclusive(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def git_state_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--hyperjax-root", type=Path, default=(Path.cwd() / "third_party/hyperjax")
    )
    args = parser.parse_args()
    report = collect_full_git_state(args.experiment_root, args.hyperjax_root)
    write_json_exclusive(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    environment_main()
