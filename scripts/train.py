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
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from run_source import REPO, hyperjax_root, lookup, run_source


def hyperjax_replica(target: Path) -> None:
    """Copy the recorded files outside Git so the trainer checks the source hash."""
    root = hyperjax_root()
    shutil.copytree(root / "src", target / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "uv.lock", ".hyperjax-replica.json"):
        shutil.copy2(root / name, target / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run_id from configs/RUNS.csv")
    parser.add_argument("--output", required=True, type=Path, help="parent folder for run outputs")
    args = parser.parse_args()
    run = lookup(args.run)
    with TemporaryDirectory() as work:
        replica = Path(work) / "hyperjax"
        hyperjax_replica(replica)
        source = run_source(run, Path(work))
        env = dict(
            os.environ,
            HYPERGAN_EXPERIMENT_ROOT=str(REPO),
            HYPERGAN_HYPERJAX_ROOT=str(replica),
            PYTHONPATH=os.pathsep.join([str(replica / "src"), str(source)]),
        )
        output = (args.output / args.run / "artifacts").resolve()
        subprocess.run(
            [
                sys.executable,
                "-m",
                run["trainer"],
                "--config",
                str(REPO / run["config"]),
                "--output",
                str(output),
            ],
            cwd=REPO,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
