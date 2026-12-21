"""Check that the pilot's evaluator reads every test set, on a few images of each.

``python -m validation.check_evaluator_on_test_sets --output <dir> [--analysis-script <frozen script>]``

For every training dataset: the run configuration of seed 4001 of one arm, with the manifests replaced by small
parts of the real ones (written into ``<dir>``; the image files are the prepared files and are verified by their
SHA-256 as in a run): 64 training rows and the first validation rows, and for every test set of the dataset
(the internal one and the external ones) all rows of its first images.  The arm is trained for 20 updates and
evaluated by ``train.pilot_evaluate``.  This is a check of reading, tiling and file formats at the image sizes
of the sets; the network is untrained and no value of a measure is reported.

Writes ``<dir>/check_evaluator_on_test_sets.json``: per test set the SHA-256 and row count of the full manifest,
the image sizes, the rows evaluated per level, whether every measure is finite where it must be, and what the
checks of the frozen analysis script say about the metric table (levels and columns; unit and row counts are
those of the part).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from train.config import load_config
from train.pilot_evaluate import evaluate
from train.pilot_registry import load_analysis, sha256_file
from train.run import train
from validation.make_pilot_configs import DATASETS, run_config

SEED = 4001
TRAIN_ROWS = 64
PROBE_IMAGES = 4
EXTERNAL_IMAGES = 2
MEASURES = ("psnr_db", "ssim", "ms_ssim", "psnr_db_input", "ssim_input", "ms_ssim_input")


def _part_of_test(manifest: str, dataset: str, images: int, trained: str) -> pd.DataFrame:
    frame = pd.read_parquet(manifest)
    frame = frame[(frame["dataset"] == dataset) & (frame["partition"] == "test")]
    first = sorted(set(frame.loc[(frame["level"] == trained) & (frame["replicate"] == 0), "sample_id"]))[:images]
    return frame[frame["sample_id"].isin(first)]


def check_dataset(dataset: str, arm: str, output: Path, device: torch.device, analysis) -> dict[str, object]:
    content = run_config(dataset, arm, SEED)
    folder = output / dataset
    (folder / "manifests").mkdir(parents=True, exist_ok=True)
    train_frame = pd.read_parquet(content["data"]["train_manifest"])
    trained = sorted(set(train_frame.loc[train_frame["partition"] == "train", "level"]))[0]
    part = pd.concat([train_frame[train_frame["partition"] == "train"].head(TRAIN_ROWS),
                      train_frame[train_frame["partition"] == "validation"].head(PROBE_IMAGES)])
    part.to_parquet(folder / "manifests" / "train_part.parquet", index=False)
    full = {"train": content["data"]["train_manifest"]}
    content["data"]["train_manifest"] = str(folder / "manifests" / "train_part.parquet")
    for index, test_set in enumerate(content["pilot"]["test_sets"]):
        full[test_set["name"]] = test_set["manifest"]
        rows = _part_of_test(test_set["manifest"], test_set["dataset"], PROBE_IMAGES if index == 0 else EXTERNAL_IMAGES, trained)
        path = folder / "manifests" / f"{test_set['name']}_part.parquet"
        rows.to_parquet(path, index=False)
        test_set["manifest"] = str(path)
    content["data"]["test_manifest"] = content["pilot"]["test_sets"][0]["manifest"]
    content["recipe"].update(reconstruction_warmup_updates=10, adversarial_updates=10)
    content["checkpoint_fractions"] = [0.0, 1.0]
    content["pilot"]["probe_images"] = PROBE_IMAGES
    config_path = folder / "config.yaml"
    config_path.write_text(yaml.safe_dump(content, sort_keys=False))
    config = load_config(config_path)
    run = folder / "run"
    if train(config, run, device=device) != 0 or evaluate(config, run, device=device) != 0:
        raise RuntimeError(f"{dataset}: training or evaluation did not complete")
    record = json.loads((run / "run.json").read_text())
    result: dict[str, object] = {"arm": arm, "updates": record["updates_done"], "trained_level": trained, "test_sets": {}}
    for test_set in config.pilot.test_sets:
        table = pd.read_csv(run / f"metrics__{test_set.name}.csv", dtype={"source_unit_id": str, "patient_id": str, "level": str})
        manifest = pd.read_parquet(full[test_set.name])
        rows = pd.read_parquet(test_set.manifest)
        where_finite = table if analysis is None else table[table["level"].isin(_main_levels(analysis, test_set.name))]
        entry = {
            "full_manifest": full[test_set.name], "full_manifest_sha256": sha256_file(full[test_set.name]), "full_manifest_rows": int(len(manifest)),
            "full_manifest_units": int(manifest["patient_id"].nunique()), "image_sizes": sorted({(int(w), int(h)) for w, h in zip(rows["width"], rows["height"])}),
            "images_evaluated": int(rows["sample_id"].nunique()), "rows_evaluated": int(len(table)),
            "rows_per_level": {str(level): int(count) for level, count in table["level"].value_counts().sort_index().items()},
            "all_rows_of_the_part_in_the_table": sorted(table["source_unit_id"]) == sorted(str(value) for value in rows["source_unit_id"]),
            "measures_finite_at_trained_and_harder_levels": bool(np.isfinite(where_finite[list(MEASURES)].to_numpy(dtype=np.float64)).all()),
        }
        if analysis is not None:
            spec = {**(analysis.DATASETS.get(test_set.name) or analysis.EXTERNAL[test_set.name]), "units": None, "rows": None}
            entry["problems_found_by_the_frozen_script"] = analysis.check_metrics(analysis._read_csv(run / f"metrics__{test_set.name}.csv"), spec, test_set.name)
        result["test_sets"][test_set.name] = entry
    diagnostics = pd.read_csv(run / "diagnostics.csv", keep_default_na=False)
    result["diagnostics_rows"] = int(len(diagnostics))
    result["ladder_levels"] = sorted(site.split(":", 1)[1] for site in set(diagnostics.loc[diagnostics["quantity"] == "ladder_gain", "site"]))
    return result


def _main_levels(analysis, name: str) -> list[str]:
    spec = analysis.DATASETS.get(name) or analysis.EXTERNAL[name]
    return [spec["trained"], *spec["harder"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", default="lnunet")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--analysis-script", default=None)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    analysis = load_analysis(Path(arguments.analysis_script)) if arguments.analysis_script else None
    results = {}
    for dataset in arguments.datasets:
        results[dataset] = check_dataset(dataset, arguments.arm, output, torch.device(arguments.device), analysis)
        sets = results[dataset]["test_sets"]
        print(f"{dataset}: " + "; ".join(f"{name} {entry['rows_evaluated']} rows of {entry['images_evaluated']} images" for name, entry in sets.items()), flush=True)
        (output / "check_evaluator_on_test_sets.json").write_text(json.dumps(
            {"what": "the evaluator on a few images of every test set; untrained network, no value of a measure reported", "datasets": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
