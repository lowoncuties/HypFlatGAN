"""Locate a registered run and prepare its source without changing the checkout."""

import csv
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def lookup(run_id: str) -> dict[str, str]:
    with (REPO / "configs/RUNS.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["run_id"] == run_id:
                return record
    raise SystemExit(f"Unknown run {run_id!r}. See configs/RUNS.csv.")


def hyperjax_root() -> Path:
    root = Path(os.environ.get("HYPERGAN_HYPERJAX_ROOT", REPO / "third_party/hyperjax")).resolve()
    for name in ("src/hyperjax", "pyproject.toml", "uv.lock", ".hyperjax-replica.json"):
        if not (root / name).exists():
            raise SystemExit(
                f"Missing HyperJAX file or directory {root / name}. "
                "Set HYPERGAN_HYPERJAX_ROOT to the original replica."
            )
    return root


def run_source(run: dict[str, str], work: Path) -> Path:
    source = REPO / "src"
    if not run["patch"]:
        return source
    shutil.copytree(source, work / "src", ignore=shutil.ignore_patterns("__pycache__"))
    with (REPO / run["patch"]).open() as patch:
        subprocess.run(["patch", "-p1", "-s"], cwd=work, stdin=patch, check=True)
    return work / "src"
