"""Checks that use only the public checkout and the CPU analysis environment."""

import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hypergan_exp.evaluation.predictions import load_prediction

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_core_registry_matches_configs_and_metrics():
    runs = records("configs/RUNS.csv")
    configs = {ROOT / r["config"] for r in runs}
    assert len(configs) == len(runs) == 188
    assert configs == set((ROOT / "configs/runs").glob("*.yaml"))
    for row in runs:
        assert Path(row["config"]).stem == row["run_id"]
        if row["patch"]:
            assert (ROOT / row["patch"]).is_file()

    tested = {
        r["run_id"]
        for r in runs
        if r["block"].startswith("follow-up") and "learning-rate selection" not in r["block"]
    }
    comparisons = {
        "a10eq_jsrt_bone_ee_m7_seed1001",
        "a10eq_jsrt_bone_ee_noiseaug_seed1001",
        "jsrt_bone_ee_m7_generator_confirmatory_fold0_seed1001",
    }
    manifest = (ROOT / "data/metrics_SHA256SUMS.txt").read_text().splitlines()
    assert len(manifest) == 160
    assert {line.split()[1] for line in manifest} == {
        f"{run}_test_metrics.parquet" for run in tested | comparisons
    }


def test_incomplete_metrics_stop_before_any_analysis(tmp_path):
    name = (ROOT / "data/metrics_SHA256SUMS.txt").read_text().splitlines()[0].split()[1]
    (tmp_path / name).touch()
    process = subprocess.run(
        [sys.executable, ROOT / "analysis/reproduce_paper.py"],
        cwd=tmp_path,
        env=dict(os.environ, HGC_METRICS="."),
        capture_output=True,
        text=True,
    )
    assert process.returncode != 0
    assert "Missing 159 of 160" in process.stderr
    assert not process.stdout


def test_transfer_rates_and_seeds_match_the_measured_runs():
    folder = "transfer/results/fixed_analysis/"
    selected = {
        (r["train_dataset"], arm): float(r["selected_multiplier"])
        for r in records(folder + "T9_lr_selection.csv")
        for arm in r["arms"].split()
    }
    measured = {
        (r["train_dataset"], r["arm"]): float(r["learning_rate_multipliers"])
        for r in records(folder + "T6_compute.csv")
    }
    assert len(selected) == 40
    assert selected == measured

    trials = records("transfer/results/lr_selection.csv")
    tested = {(r["train_dataset"], r["arm"], float(r["multiplier"])) for r in trials}
    assert len(tested) == len(trials) == 146
    assert all((*pair, rate) in tested for pair, rate in selected.items())
    runs = records(folder + "T1_runs.csv")
    assert len(runs) == 200 and sum(r["valid"] == "True" for r in runs) == 191
    assert {(r["train_dataset"], r["arm"], int(r["seed"])) for r in runs} == {
        (*pair, seed) for pair in measured for seed in range(4001, 4006)
    }


def test_transfer_precision_exceptions():
    rows = records("transfer/results/precision_checks.csv")
    maxima = {}
    exceptions = set()
    for row in rows:
        value = float(row["relative_difference"])
        if row["dtype"] == "float64":
            label = row["measure"]
            maxima[label] = max(maxima.get(label, 0), value)
        if value > float(row["limit"]):
            exceptions.add((row["dtype"], row["rtx_device"], row["case"]))
    assert maxima == {"forward_max": 3.812e-14, "gradient_array_l2": 4.459e-13, "update_l2": 5.158e-12}
    assert exceptions == {
        ("float32", card, case)
        for card in ("RTX A6000", "RTX 4090")
        for case in ("joint-c0", "joint-ee_scal")
    }


@pytest.mark.parametrize("suffix", [".png", ".npz"])
def test_prediction_reader(tmp_path, suffix):
    path = tmp_path / ("image" + suffix)
    pixels = np.array([[0, 1], [32768, 65535]], dtype=np.uint16)
    expected = pixels[..., None].astype(np.float32) / 65535
    if suffix == ".png":
        Image.fromarray(pixels).save(path)
    else:
        np.savez(path, prediction=expected)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(load_prediction(path, expected_sha256=digest), expected)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_prediction(path, expected_sha256="0" * 64)


def test_reject_out_of_range_predictions(tmp_path):
    path = tmp_path / "image.npz"
    np.savez(path, prediction=np.array([[[1.01]]]))
    with pytest.raises(ValueError, match="invalid saved prediction"):
        load_prediction(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
