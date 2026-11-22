"""Train one run of the paper from its resolved configuration (one CUDA GPU).

Usage (from the repository root):
    python scripts/train.py --run <run_id from configs/RUNS.csv> --output runs/

Data paths in the configurations are relative to the repository root (data/raw/, data/manifests/;
see data/README.md). The trainer verifies that HyperJAX matches the hash recorded in the
configuration; it does so on a copy outside any Git work tree, which this script prepares.
Runs with a patch in configs/RUNS.csv (the three zero-bias controls) train on a patched copy of src/.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HYPERJAX = REPO / "third_party" / "hyperjax"


def hyperjax_replica() -> Path:
    """Copy src, pyproject.toml, uv.lock and the replica record to a directory outside Git."""
    target = Path(tempfile.mkdtemp(prefix="hyperjax-replica-"))
    shutil.copytree(HYPERJAX / "src", target / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "uv.lock", ".hyperjax-replica.json"):
        shutil.copy2(HYPERJAX / name, target / name)
    return target


def patched_source(patch: Path) -> Path:
    """Copy src/ outside the repository and apply a run-specific patch to it."""
    target = Path(tempfile.mkdtemp(prefix="hypergan-src-"))
    shutil.copytree(REPO / "src", target / "src", ignore=shutil.ignore_patterns("__pycache__"))
    with patch.open() as fh:
        subprocess.run(["patch", "-p1", "-s"], cwd=target, stdin=fh, check=True)
    return target / "src"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run_id from configs/RUNS.csv")
    parser.add_argument("--output", required=True, type=Path, help="parent folder for run outputs")
    args = parser.parse_args()
    runs = {row["run_id"]: row for row in csv.DictReader((REPO / "configs" / "RUNS.csv").open())}
    if args.run not in runs:
        sys.exit(f"unknown run {args.run!r}; see configs/RUNS.csv")
    run = runs[args.run]
    replica = hyperjax_replica()
    source = patched_source(REPO / run["patch"]) if run.get("patch") else REPO / "src"
    env = dict(os.environ,
               HYPERGAN_EXPERIMENT_ROOT=str(REPO),
               HYPERGAN_HYPERJAX_ROOT=str(replica),
               PYTHONPATH=os.pathsep.join([str(replica / "src"), str(source)]))
    output = (args.output / args.run / "artifacts").resolve()
    subprocess.run([sys.executable, "-m", run["trainer"], "--config", str(REPO / run["config"]),
                    "--output", str(output)], cwd=REPO, env=env, check=True)


if __name__ == "__main__":
    main()
