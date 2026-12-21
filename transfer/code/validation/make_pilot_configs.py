"""Materialize the registered transfer and tuning configurations from the study tables."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml
from models import PILOT_ARMS
from train.config import BASE_LEARNING_RATE

ROOT = Path(__file__).resolve().parents[1]
PREPARED = "data/prepared"
DATASETS = ("mayo_ldct_abdomen", "mayo_ldct_chest", "m4raw_denoise", "ct2xr_bone")
ARMS = tuple(PILOT_ARMS)
SEEDS = (4001, 4002, 4003, 4004, 4005)
TUNING_SEED = 4000
LR_CANDIDATES = (0.3, 1.0, 3.0)
LR_EXTENSION = (0.1, 10.0)
CHECKPOINT_FRACTIONS = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
# External test set -> training dataset whose networks it tests, value of the manifest's dataset column, state.
EXTERNAL = {
    "jsrt_bone_anchor": {"train_dataset": "ct2xr_bone", "dataset": "jsrt_bone", "state": "prepared"},
    "szch_des": {"train_dataset": "ct2xr_bone", "dataset": "szch_des", "state": "prepared"},
    "lodopab_ct_external": {
        "train_dataset": "mayo_ldct_chest",
        "dataset": "lodopab_ct_external",
        "state": "prepared",
    },
    "fastmri_knee_external": {
        "train_dataset": "m4raw_denoise",
        "dataset": "fastmri_knee_external",
        "state": "prepared",
    },
}


def multiplier_label(multiplier: float) -> str:
    return f"{multiplier:g}"


def run_id(dataset: str, arm: str, seed: int) -> str:
    return f"{dataset}__{arm}__seed{seed}"


def tuning_id(dataset: str, arm: str, multiplier: float) -> str:
    return f"{dataset}__{arm}__lr{multiplier_label(multiplier)}"


def _data(dataset: str) -> dict[str, object]:
    return {
        "dataset": dataset,
        "train_root": f"{PREPARED}/{dataset}/data",
        "train_manifest": f"{PREPARED}/{dataset}/manifests/{dataset}_splitA_train.parquet",
        "train_partition": "train",
        "test_root": f"{PREPARED}/{dataset}/data",
        "test_manifest": f"{PREPARED}/{dataset}/manifests/{dataset}_splitA_test.parquet",
        "test_partition": "test",
        "decode_workers": 32,
    }


def test_sets(dataset: str, external: dict[str, dict] | None = None) -> list[dict[str, str]]:
    external = EXTERNAL if external is None else external
    data = _data(dataset)
    sets = [
        {
            "name": dataset,
            "dataset": dataset,
            "root": data["test_root"],
            "manifest": data["test_manifest"],
            "partition": "test",
        }
    ]
    for name, entry in external.items():
        if entry["train_dataset"] == dataset and entry["state"] == "prepared":
            sets.append(
                {
                    "name": name,
                    "dataset": entry["dataset"],
                    "root": f"{PREPARED}/{name}/data",
                    "manifest": f"{PREPARED}/{name}/manifests/{name}_test.parquet",
                    "partition": "test",
                }
            )
    return sets


def _recipe(arm: str, multiplier: float, warmup: int, joint: int) -> dict[str, object]:
    rate = BASE_LEARNING_RATE * multiplier
    return {
        "learning_rate_generator": rate,
        "learning_rate_discriminator": rate,
        "microbatch_size": 8,
        "reconstruction_warmup_updates": warmup,
        "adversarial_updates": joint,
        "gaussian_sigma_max_8bit": PILOT_ARMS[arm][1],
    }


def _evaluation(dataset: str) -> dict[str, object]:
    # The tiled inference pads an image by 64 pixels and cuts 256-pixel tiles at a stride of 128: four tiles for the
    # 256-pixel images of M4Raw, nine for LoDoPaB-CT (362) and fastMRI knee (320), 16 or more elsewhere.  The tile
    # batch does not change a result; four avoids filling the batch of an M4Raw image with repeated tiles.
    return {
        "corruption_profile": "manifest",
        "tile_batch_size": 4 if dataset == "m4raw_denoise" else 8,
        "metric_workers": 12,
    }


def run_config(
    dataset: str, arm: str, seed: int, multiplier: float = 1.0, external: dict[str, dict] | None = None
) -> dict[str, object]:
    return {
        "run_id": run_id(dataset, arm, seed),
        "arm": arm,
        "seed": seed,
        "data": _data(dataset),
        "recipe": _recipe(arm, multiplier, 5_000, 95_000),
        "evaluation": _evaluation(dataset),
        "checkpoint_fractions": list(CHECKPOINT_FRACTIONS),
        "learning_rate_selection": "pilot protocol, section 6: multiplier selected per dataset and arm family on the validation partition",
        "pilot": {
            "kind": "run",
            "learning_rate_multiplier": multiplier,
            "quarter_turns": False,
            "validation_partition": "validation",
            "test_sets": test_sets(dataset, external),
            "probe_images": 16,
            "checkpoint_optimizer": True,
        },
    }


def tuning_config(dataset: str, arm: str, multiplier: float) -> dict[str, object]:
    return {
        "run_id": tuning_id(dataset, arm, multiplier),
        "arm": arm,
        "seed": TUNING_SEED,
        "data": _data(dataset),
        "recipe": _recipe(arm, multiplier, 1_000, 19_000),
        "evaluation": _evaluation(dataset),
        "checkpoint_fractions": [1.0],
        "learning_rate_selection": "pilot protocol, section 6: tuning run",
        "pilot": {
            "kind": "tuning",
            "learning_rate_multiplier": multiplier,
            "quarter_turns": False,
            "validation_partition": "validation",
            "test_sets": [],
            "probe_images": 16,
            "checkpoint_optimizer": False,
        },
    }


def write(path: Path, content: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def materialize(output: Path) -> None:
    results = ROOT.parent / "results"
    selected = {}
    with (results / "fixed_analysis/T9_lr_selection.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for arm in row["arms"].split():
                pair = row["train_dataset"], arm
                if pair in selected:
                    raise ValueError(f"Duplicate selection for {pair}")
                selected[pair] = float(row["selected_multiplier"])
    with (results / "lr_selection.csv").open(newline="") as stream:
        trials = [
            (row["train_dataset"], row["arm"], float(row["multiplier"]))
            for row in csv.DictReader(stream)
        ]

    if selected.keys() != {(dataset, arm) for dataset in DATASETS for arm in ARMS}:
        raise ValueError("Incomplete transfer learning-rate selections")
    if len(trials) != 146 or len(set(trials)) != 146:
        raise ValueError("Expected 146 distinct validation trials")
    if any((*pair, rate) not in trials for pair, rate in selected.items()):
        raise ValueError("Missing validation score for a selected rate")

    for (dataset, arm), multiplier in selected.items():
        for seed in SEEDS:
            content = run_config(dataset, arm, seed, multiplier)
            write(output / "runs" / f"{content['run_id']}.yaml", content)
    for dataset, arm, multiplier in trials:
        content = tuning_config(dataset, arm, multiplier)
        write(output / "tuning" / f"{content['run_id']}.yaml", content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/pilot")
    materialize(parser.parse_args().output)


if __name__ == "__main__":
    main()
