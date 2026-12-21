"""Sensitivity analysis of the transfer study with every completed run (post hoc, not part of the fixed plan).

The fixed analysis (analyse_pilot.py) leaves out a run whose mean PSNR at the trained level does not exceed that
of the unmodified input, and with that run its seed in every contrast of its arm. This script runs the same code
with that one rule switched off, so that all completed runs enter every table, contrast, margin, correction for
multiple tests and outcome. Nothing else differs: the fixed script is loaded from its file, checked against its
recorded SHA-256, and only the validity flag of a run is replaced.

    python sensitivity_all_seeds.py --script analyse_pilot.py --runs RUNS --out OUT \
        --predictions predictions_v1.csv --predictions-addendum predictions_v1_addendum1.csv

It writes the tables of the fixed script (T1 to T9, analysis_manifest.json) into OUT, which must not exist, and
sensitivity_manifest.json, which names the runs that the fixed analysis leaves out. The output of the fixed
analysis is not read and not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

FIXED_SCRIPT_SHA256 = "dfeb3399561c1d6dfdb536de3249cc567a589555982b38fa31e91284b796e254"


def load_fixed_script(path: Path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FIXED_SCRIPT_SHA256:
        raise SystemExit(f"{path} is not the fixed analysis script (sha256 {digest})")
    spec = importlib.util.spec_from_file_location("analyse_pilot", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["analyse_pilot"] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--script", required=True, type=Path, help="the fixed analyse_pilot.py")
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--predictions-addendum", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; the sensitivity analysis writes into a new folder")

    fixed = load_fixed_script(args.script)
    fixed_measures = fixed.run_measures

    def measures_without_validity_rule(frame, spec, task):
        unit_table, summary = fixed_measures(frame, spec, task)
        summary["valid_by_identity_rule"] = True
        return unit_table, summary

    fixed.run_measures = measures_without_validity_rule
    try:
        result = fixed.analyse(args.runs, args.out, args.predictions, addendum_path=args.predictions_addendum)
    except fixed.Refusal as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 2

    runs = result["tables"]["T1_runs"]
    by_rule = runs["psnr_trained"] > runs["psnr_identity_trained"]
    excluded = runs.loc[~by_rule, ["train_dataset", "arm", "seed", "psnr_trained", "psnr_identity_trained"]]
    manifest = {
        "analysis": "sensitivity, all completed runs (the validity rule of the fixed analysis is not applied)",
        "status": "post hoc; the fixed analysis and its output are unchanged",
        "fixed_script_sha256": FIXED_SCRIPT_SHA256,
        "this_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runs_entering": int(len(result["valid"])),
        "runs_left_out_by_the_fixed_analysis": excluded.to_dict("records"),
        "claim": result["claim"],
    }
    text = json.dumps(manifest, indent=2, sort_keys=True, default=str)
    (args.out / "sensitivity_manifest.json").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
