"""Checks of the task-measure stage on real data, written as one JSON record.

    python -m data.check_task_stage --feasibility <records of the feasibility check> --identity <folder> \
        --demo <folder> --smoke <folder with <dataset>/run/metrics__<dataset>.csv> --analysis <frozen analyse_pilot.py> \
        --out <file>

1. Identity. `<identity>/<test_set>/task__<test_set>.csv` was written by the stage with the degraded inputs in
   the place of the restored images. Its values must reproduce the feasibility records: for CT and MRI the mean
   Dice of the unit's inputs against the reference masks at the trained and at the hardest level, for the
   radiographs the mean score of the inputs at every level.
2. Acceptance. `<demo>/<test_set>/task__<test_set>.csv` was written by the stage from images restored by a smoke
   checkpoint. The frozen analysis script must read it and, together with the metric table of that smoke run, give
   `task_trained` and `task_harder` of the unit: the value at the trained level and the mean over the harder levels.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from .task_stage import TEST_SETS

# Largest allowed difference from the feasibility records. CT and MRI: a second run of the segmentation tool on
# the same volume (other process, other thread layout) may move single voxels of a mask; radiographs: arithmetic.
LIMITS = {"ct": 2e-3, "mri": 2e-3, "xr": 1e-9}
HARDEST = {"ct": ("input_alpha_1", "input_alpha_3"), "mri": ("input_x1", "input_x3")}


def _table(path: Path) -> dict:
    import pandas as pd

    frame = pd.read_csv(path, dtype={"patient_id": str, "level": str})
    return {(r["patient_id"], r["level"]): float(r["value"]) for r in frame.to_dict("records")}


def identity(test_set: str, table: Path, feasibility: Path) -> dict:
    spec = TEST_SETS[test_set]
    values = _table(table)
    units = sorted({u for u, _ in values})
    trained, hardest = spec["levels"][0], spec["levels"][-1]
    rows = []
    if spec["kind"] == "ct":
        for unit in units:
            record = json.loads((feasibility / test_set / f"{unit}.json").read_text())["dice_against_reference_view"]
            for level, key in zip((trained, hardest), HARDEST["ct"]):
                rows.append((unit, level, values[(unit, level)], float(np.mean(list(record[key].values())))))
    elif spec["kind"] == "mri":
        records = json.loads((feasibility / test_set / "mri_records.json").read_text())["volumes"]
        for unit in units:
            for level, key in zip((trained, hardest), HARDEST["mri"]):
                recorded = [v for r in records if r["subject"] == unit for v in r["dice"][key].values()]
                rows.append((unit, level, values[(unit, level)], float(np.mean(recorded))))
    else:
        sets = json.loads((feasibility / "radiographs.json").read_text())["sets"]
        record = next(s for s in sets if s["set"] == test_set and s["bone_image"].startswith("the dataset"))
        if len(units) != record["units"]:
            raise ValueError("the radiograph check needs every unit of the test set")
        for level in spec["levels"]:
            rows.append(("all units", level, float(np.mean([values[(u, level)] for u in units])),
                         float(record["score_of_the_input"][level]["mean"])))
    largest = max(abs(a - b) for _, _, a, b in rows)
    return {"units": units if spec["kind"] != "xr" else len(units), "compared": [
                {"unit": u, "level": level, "stage": a, "feasibility_record": b, "difference": a - b} for u, level, a, b in rows],
            "largest_difference": largest, "limit": LIMITS[spec["kind"]], "passed": bool(largest <= LIMITS[spec["kind"]])}


def acceptance(test_set: str, table: Path, metrics: Path, analysis) -> dict:
    spec = analysis.DATASETS[test_set]
    task = analysis._read_csv(table)
    frame = analysis._read_csv(metrics)
    measures, _ = analysis.run_measures(frame, spec, task)
    own = _table(table)
    units = sorted(set(measures.index) & {u for u, _ in own})
    rows = []
    for unit in units:
        trained = own[(unit, spec["trained"])]
        harder = float(np.mean([own[(unit, level)] for level in spec["harder"]]))
        rows.append({"unit": unit, "task_trained": float(measures.loc[unit, "task_trained"]), "task_harder": float(measures.loc[unit, "task_harder"]),
                     "table_trained": trained, "table_mean_of_harder": harder})
    largest = max([abs(r["task_trained"] - r["table_trained"]) for r in rows] + [abs(r["task_harder"] - r["table_mean_of_harder"]) for r in rows]) if rows else float("nan")
    return {"columns": list(task.columns), "rows": int(len(task)), "units_in_table_and_metrics": units, "values": rows,
            "largest_difference": largest, "limit": 1e-12, "passed": bool(rows and largest <= 1e-12 and list(task.columns) == ["patient_id", "level", "value"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feasibility", required=True, type=Path)
    parser.add_argument("--identity", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    import sys

    sys.dont_write_bytecode = True                   # nothing is written next to the frozen script
    module_spec = importlib.util.spec_from_file_location("analyse_pilot_frozen", args.analysis)
    analysis = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(analysis)
    import hashlib

    result = {"analysis_script_sha256": hashlib.sha256(args.analysis.read_bytes()).hexdigest(), "identity": {}, "acceptance": {}}
    for test_set in TEST_SETS:
        table = args.identity / test_set / f"task__{test_set}.csv"
        if table.is_file():
            result["identity"][test_set] = identity(test_set, table, args.feasibility)
        table = args.demo / test_set / f"task__{test_set}.csv"
        if table.is_file():
            result["acceptance"][test_set] = {**acceptance(test_set, table, args.smoke / test_set / "run" / f"metrics__{test_set}.csv", analysis),
                                              "status": json.loads((table.parent / "task_status.json").read_text())}
    result["passed"] = bool(result["identity"] and result["acceptance"]
                            and all(v["passed"] for v in result["identity"].values())
                            and all(v["passed"] for v in result["acceptance"].values()))
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for part in ("identity", "acceptance"):
        for name, value in result[part].items():
            print(part, name, "largest difference", value["largest_difference"], "limit", value["limit"], "passed", value["passed"])


if __name__ == "__main__":
    main()
