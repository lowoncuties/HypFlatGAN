"""Summary of the feasibility records of the task-relevant measures, with the criteria of protocol section 5.

    python -m data.task_feasibility_summary --records <folder with the records> --out <summary.json>

A measure is used on a test set only if the model runs on all reference volumes, finds every listed structure in
at least three quarters of the units (a structure that fails is removed from the list), and if the degraded inputs
at the hardest level score lower than at the trained level. The score of a unit is the mean Dice over the listed
structures that are kept (MRI: also over the contrasts of the subject).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

MIN_SHARE_OF_UNITS = 0.75


def _mean(values) -> float | None:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(values)) if values else None


def ct_summary(folder: Path, expected_units: int) -> dict:
    records = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    if not records:
        return {"units": 0}
    structures = list(records[0]["volume_ml"]["reference_hu"])
    needed = math.ceil(MIN_SHARE_OF_UNITS * len(records))
    found = {view: {s: int(sum(r["volume_ml"][view][s] > 0.0 for r in records)) for s in structures}
             for view in ("reference_hu", "reference_view")}
    out = {"units": len(records), "expected_units": expected_units, "patients": [r["patient"] for r in records],
           "model_ran_on_all_reference_volumes": len(records) == expected_units,
           "versions": records[0].get("versions"), "threads": records[0]["threads"],
           "seconds_per_volume_mean": float(np.mean([v for r in records for v in r["seconds"].values()])),
           "seconds_per_volume_max": float(np.max([v for r in records for v in r["seconds"].values()])),
           "slices_min_max": [int(min(r["geometry"]["slices"] for r in records)),
                              int(max(r["geometry"]["slices"] for r in records))],
           "slice_spacing_mm": sorted({round(r["geometry"]["slice_spacing"], 3) for r in records}),
           "prepared_files": {"compared_slices": int(sum(r["prepared_files"]["compared_slices"] for r in records)),
                              "different_files": int(sum(r["prepared_files"]["different_files"] for r in records))},
           "units_needed_per_structure": needed, "units_in_which_found": found,
           "median_volume_ml": {view: {s: float(np.median([r["volume_ml"][view][s] for r in records]))
                                       for s in structures} for view in ("reference_hu", "reference_view")}}
    for reference in ("reference_hu", "reference_view"):
        key = f"dice_against_{reference}"
        kept = [s for s in structures if found[reference][s] >= needed]
        views = [v for v in ("reference_view", "input_alpha_1", "input_alpha_3") if v in records[0][key]]
        per_structure = {view: {s: _mean([r[key][view][s] for r in records]) for s in structures} for view in views}
        unit_scores = {view: [_mean([r[key][view][s] for s in kept]) for r in records] for view in views}
        block = {"structures_kept": kept, "structures_removed": [s for s in structures if s not in kept],
                 "mean_dice_per_structure": per_structure,
                 "unit_score_mean": {view: _mean(unit_scores[view]) for view in views},
                 "unit_score_min": {view: float(np.nanmin(np.array(unit_scores[view], dtype=float))) for view in views}}
        trained, hardest = (np.array(unit_scores[v], dtype=float) for v in ("input_alpha_1", "input_alpha_3"))
        block["units_where_hardest_scores_lower_than_trained"] = int(np.sum(hardest < trained))
        block["hardest_minus_trained_mean"] = float(np.nanmean(hardest - trained))
        block["criteria_met"] = bool(out["model_ran_on_all_reference_volumes"] and len(kept) > 0
                                     and np.nanmean(hardest) < np.nanmean(trained))
        out[key] = block
    return out


def mri_summary(path: Path, expected_units: int) -> dict:
    data = json.loads(path.read_text())
    volumes = data["volumes"]
    structures = list(data["structures"])
    subjects = sorted({v["subject"] for v in volumes})
    needed = math.ceil(MIN_SHARE_OF_UNITS * len(subjects))
    # a structure is found in a unit if the reference volume of every contrast of the subject holds it
    found = {s: int(sum(all(v["volume_ml"][s] > 0.0 for v in volumes if v["subject"] == subject)
                        for subject in subjects)) for s in structures}
    kept = [s for s in structures if found[s] >= needed]
    out = {"units": len(subjects), "expected_units": expected_units, "volumes": len(volumes),
           "model_ran_on_all_reference_volumes": len(subjects) == expected_units and len(volumes) == 3 * expected_units,
           "units_needed_per_structure": needed, "units_in_which_found": found, "structures_kept": kept,
           "structures_removed": [s for s in structures if s not in kept],
           "median_volume_ml": {s: float(np.median([v["volume_ml"][s] for v in volumes])) for s in structures},
           "labels_in_reference_min_median": [int(min(v["labels_in_reference"] for v in volumes)),
                                              float(np.median([v["labels_in_reference"] for v in volumes]))]}
    for level in ("input_x1", "input_x3"):
        out[f"mean_dice_per_structure_{level}"] = {s: _mean([v["dice"][level][s] for v in volumes]) for s in structures}
        out[f"mean_dice_per_contrast_{level}"] = {
            c: _mean([_mean([v["dice"][level][s] for s in kept]) for v in volumes if v["contrast"] == c])
            for c in sorted({v["contrast"] for v in volumes})}
    unit = {level: np.array([_mean([v["dice"][level][s] for v in volumes if v["subject"] == subject for s in kept])
                             for subject in subjects], dtype=float) for level in ("input_x1", "input_x3")}
    out["unit_score_mean"] = {level: float(np.nanmean(values)) for level, values in unit.items()}
    out["unit_score_min"] = {level: float(np.nanmin(values)) for level, values in unit.items()}
    out["units_where_hardest_scores_lower_than_trained"] = int(np.sum(unit["input_x3"] < unit["input_x1"]))
    out["hardest_minus_trained_mean"] = float(np.nanmean(unit["input_x3"] - unit["input_x1"]))
    between = data.get("reference_T1_against_reference_T2", [])
    out["reference_T1_against_reference_T2_mean_dice"] = {s: _mean([b[s] for b in between]) for s in structures}
    out["criteria_met"] = bool(out["model_ran_on_all_reference_volumes"] and len(kept) > 0
                               and out["unit_score_mean"]["input_x3"] < out["unit_score_mean"]["input_x1"])
    return out


def radiograph_summary(path: Path) -> list[dict]:
    out = []
    for result in json.loads(path.read_text())["sets"]:
        scores = result["score_of_the_input"]
        out.append({"set": result["set"], "bone_image": result["bone_image"], "units": result["units"],
                    "score_of_the_input_trained": scores["dose_1"]["mean"],
                    "score_of_the_input_hardest": scores[result["hardest_level"]]["mean"],
                    "units_where_hardest_scores_lower_than_trained": result["units_where_hardest_scores_lower_than_trained"],
                    "hardest_minus_trained_mean": result["mean_score_hardest_minus_trained"],
                    "synthetic_outputs": {k: v["mean"] for k, v in result["synthetic_outputs_at_the_hardest_level"].items()},
                    "criteria_met": bool(scores[result["hardest_level"]]["mean"] < scores["dose_1"]["mean"])})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary = {"rule": "protocol section 5: runs on all reference volumes; every listed structure in at least three "
                       "quarters of the units; inputs at the hardest level score lower than at the trained level"}
    for name in ("mayo_ldct_abdomen", "mayo_ldct_chest"):
        if (args.records / name).is_dir():
            summary[name] = ct_summary(args.records / name, expected_units=8)
    if (args.records / "m4raw_denoise" / "mri_records.json").is_file():
        summary["m4raw_denoise"] = mri_summary(args.records / "m4raw_denoise" / "mri_records.json", expected_units=25)
    if (args.records / "radiographs.json").is_file():
        summary["radiographs"] = radiograph_summary(args.records / "radiographs.json")
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
