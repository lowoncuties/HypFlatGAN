"""Verify every file of prepared sets against the SHA-256 recorded in their manifests.

    python -m data.check_manifest_files --prepared <data/prepared> --sets <name> ... --out <file> [--workers 4]

All manifests of a set are read; every distinct file they name is hashed once. A file that is named with two
different checksums, is missing or does not match is counted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def check_set(folder: Path, workers: int) -> dict:
    import pandas as pd

    expected: dict[str, str] = {}
    conflicts = 0
    manifests = sorted((folder / "manifests").glob("*.parquet"))
    for manifest in manifests:
        frame = pd.read_parquet(manifest, columns=["source_relpath", "source_sha256", "target_relpath", "target_sha256"])
        for rel, sha in list(zip(frame["source_relpath"], frame["source_sha256"])) + \
                list(zip(frame["target_relpath"], frame["target_sha256"])):
            conflicts += int(expected.setdefault(rel, sha) != sha)
    names = sorted(expected)
    with ThreadPoolExecutor(workers) as pool:
        digests = list(pool.map(lambda rel: _digest(folder / "data" / rel), names))
    missing = sum(d is None for d in digests)
    different = sum(d is not None and d != expected[rel] for rel, d in zip(names, digests))
    return {"manifests": [m.name for m in manifests], "files": len(names), "missing": int(missing),
            "different": int(different), "named_with_two_checksums": int(conflicts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--sets", required=True, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = {}
    for name in args.sets:
        result[name] = check_set(args.prepared / name, args.workers)
        print(name, result[name], flush=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
