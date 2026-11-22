"""Fail-closed CT-only wrapper around the real Phase 1 CUDA trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.training.phase1 import execute_phase1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_phase1_config(args.config)
    if config.experiment.dataset != "lodopab_ct_exploratory":
        raise ValueError("the LoDoPaB trainer rejects every other dataset")
    result = execute_phase1(config, args.output)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
