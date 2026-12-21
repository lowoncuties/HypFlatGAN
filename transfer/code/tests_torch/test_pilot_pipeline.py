"""The pilot's trainer, evaluator and registries end to end on a small synthetic dataset.

Checked: the files and fields of the protocol's section 10, the metric values against a recomputation from the
stored network and the plain definitions, the stored checkpoints (optimizer state included), a continued run
against an uninterrupted one for an arm with augmentation noise, the tuning score, the selection rule and the
registries against the frozen analysis script.
"""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from models import PILOT_ARMS
from pilot_data import write_dataset
from train import pilot_registry
from train.config import load_config
from train.data import decode_verified
from train.evaluate import load_generator, make_apply
from train.pilot_evaluate import DIAGNOSTIC_COLUMNS, METRIC_COLUMNS, evaluate, restorer
from train.run import train
from train.tiling import TilingSpec, tiled_inference
from validation import make_pilot_configs as design

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_SCRIPT = Path(os.environ.get("WCH_ANALYSIS_SCRIPT", ROOT.parent / "pilot" / "analyse_pilot.py"))
needs_analysis_script = pytest.mark.skipif(not ANALYSIS_SCRIPT.is_file(), reason="frozen analysis script not on this machine")
PROTOCOL_FIELDS = ("train_dataset", "arm", "seed", "updates_done", "learning_rate_multiplier", "config_sha256", "train_manifest_sha256",
                   "test_manifest_sha256", "environment_sha256", "n_parameters_generator", "train_gpu_hours", "evaluation_gpu_hours",
                   "inference_seconds_per_image", "peak_memory_gb", "gpu_model")


def _small(content: dict, paths: dict, external: dict | None = None, updates: tuple[int, int] = (2, 2)) -> dict:
    """A configuration of the design on the synthetic dataset: 32-pixel crops and tiles, a few updates."""

    content["data"].update(train_root=str(paths["root"]), train_manifest=str(paths["train"]), test_root=str(paths["root"]),
                           test_manifest=str(paths["test"]), decode_workers=2)
    content["recipe"].update(crop_size=32, reconstruction_warmup_updates=updates[0], adversarial_updates=updates[1], state_interval=2)
    content["evaluation"].update(tile_size=32, overlap=16, tile_batch_size=4, metric_workers=2)
    content["pilot"]["probe_images"] = 3
    if content["pilot"]["kind"] == "run":
        content["checkpoint_fractions"] = [0.0, 0.5, 1.0]
        dataset = content["data"]["dataset"]
        sets = [{"name": dataset, "dataset": dataset, "root": str(paths["root"]), "manifest": str(paths["test"]), "partition": "test"}]
        if external is not None:
            sets.append({"name": "jsrt_bone_anchor", "dataset": "jsrt_bone", "root": str(external["root"]), "manifest": str(external["test"]), "partition": "test"})
        content["pilot"]["test_sets"] = sets
    return content


def _write(path: Path, content: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepared")
    return {"ct2xr_bone": write_dataset(root, "ct2xr_bone", modality="XR", seed=1),
            "mayo_ldct_abdomen": write_dataset(root, "mayo_ldct_abdomen", modality="CT", seed=2),
            "jsrt": write_dataset(root, "jsrt_bone_anchor", modality="XR", seed=3, dataset_column="jsrt_bone", sixteen_bit_targets=True)}


@pytest.mark.parametrize("dataset,arm", [("ct2xr_bone", "lnunetscal"), ("mayo_ldct_abdomen", "innorm"), ("mayo_ldct_abdomen", "r0"),
                                         ("ct2xr_bone", "nafnetscalaug")])
def test_run_and_evaluation_write_the_files_of_the_protocol(dataset, arm, data, tmp_path, device):
    external = data["jsrt"] if dataset == "ct2xr_bone" else None
    config_path = _write(tmp_path / "config.yaml", _small(design.run_config(dataset, arm, 4001), data[dataset], external))
    config = load_config(config_path)
    run = tmp_path / dataset / arm / "seed4001"
    assert train(config, run, device=device) == 0
    assert evaluate(config, run, device=device) == 0

    record = json.loads((run / "run.json").read_text())
    assert all(field in record for field in PROTOCOL_FIELDS)
    assert (record["train_dataset"], record["arm"], record["seed"], record["updates_done"]) == (dataset, arm, 4001, 4)
    assert record["config_sha256"] == config.hash() and record["learning_rate_multiplier"] == 1.0
    assert record["train_manifest_sha256"] == _file_hash(data[dataset]["train"])
    assert record["test_manifest_sha256"][dataset] == _file_hash(data[dataset]["test"])
    assert record["n_parameters_generator"] == (29_158_561 if arm.startswith("nafnet") else 4_896_449)
    assert (record["nafnet_reference_commit"] is not None) == arm.startswith("nafnet")
    assert record["inference_seconds_per_image"] > 0 and record["evaluation_gpu_hours"] > 0 and record["train_gpu_hours"] > 0

    # checkpoints at the fixed updates, with the optimizer state
    steps = sorted(path.name for path in (run / "checkpoints").iterdir())
    assert steps == ["step_0000000", "step_0000002", "step_0000004"]
    optimizers = torch.load(run / "checkpoints" / "step_0000004" / "optimizers.pt", map_location="cpu", weights_only=True)
    assert optimizers["step"] == 4 and optimizers["generator_optimizer"]["state"] and optimizers["discriminator_optimizer"]["state"]

    # metric tables: one row per manifest row, the columns of the protocol, values recomputed from the definitions
    tiling = TilingSpec(32, 16, 4)
    generator = load_generator(config, run / "checkpoints" / "step_0000004" / "generator_ema.npz", device)
    apply = make_apply(generator, device)
    for test_set in config.pilot.test_sets:
        table = pd.read_csv(run / f"metrics__{test_set.name}.csv", dtype={"source_unit_id": str, "patient_id": str, "level": str})
        manifest = pd.read_parquet(test_set.manifest).sort_values("source_unit_id").reset_index(drop=True)
        assert list(table.columns) == list(METRIC_COLUMNS)
        assert list(table["source_unit_id"]) == list(manifest["source_unit_id"]) and list(table["level"]) == list(manifest["level"])
        assert list(table["patient_id"]) == [str(value) for value in manifest["patient_id"]] and list(table["replicate"]) == list(manifest["replicate"])
        for position in (0, len(table) // 2, len(table) - 1):
            row = manifest.iloc[position]
            source = decode_verified(Path(test_set.root) / row["source_relpath"], row["source_sha256"]).astype(np.float32) / np.float32(255.0)
            target = decode_verified(Path(test_set.root) / row["target_relpath"], row["target_sha256"]).astype(np.float32) / np.float32(255.0)
            prediction, _ = tiled_inference(source, apply, tiling)
            for column, image in (("psnr_db", prediction), ("psnr_db_input", source)):
                mse = float(np.mean((image.astype(np.float64) - target.astype(np.float64)) ** 2))
                assert abs(table.loc[position, column] - 10.0 * math.log10(1.0 / mse)) <= 1e-5
        assert table[["ssim", "ms_ssim", "ssim_input", "ms_ssim_input"]].to_numpy().max() <= 1.0 + 1e-9
        # where the stored input equals the reference (residual scale 0) the PSNR of the identity map is infinite
        identical = table["level"] == "alpha_0"
        assert np.isfinite(table.loc[~identical, ["psnr_db", "ssim", "ms_ssim", "psnr_db_input", "ssim_input", "ms_ssim_input"]].to_numpy()).all()
        assert np.isfinite(table[["psnr_db", "ssim", "ms_ssim"]].to_numpy()).all() and bool(np.isposinf(table.loc[identical, "psnr_db_input"]).all())

    # stored quantities
    diagnostics = pd.read_csv(run / "diagnostics.csv", dtype={"site": str, "band": str}, keep_default_na=False)
    assert list(diagnostics.columns) == list(DIAGNOSTIC_COLUMNS)
    assert sorted(diagnostics["checkpoint"].unique()) == [0, 2, 4]
    noise = diagnostics[diagnostics["quantity"] == "noise_gain"]
    assert set(noise["site"]) == {"end_to_end"} and len(noise) == 3 * 5
    ladder = diagnostics[diagnostics["quantity"] == "ladder_gain"]
    harder = {"ct2xr_bone": ["dose_0.3", "dose_0.1", "dose_0.03", "dose_0.01", "dose_0.003"], "mayo_ldct_abdomen": ["alpha_1.5", "alpha_2", "alpha_3"]}[dataset]
    assert set(ladder["site"]) == {f"end_to_end:{level}" for level in harder} and set(ladder["checkpoint"]) == {4}
    quantities = set(diagnostics["quantity"])
    assert {"activation_rms", "bias_to_kernel", "bias_share", "noise_gain", "ladder_gain"} <= quantities
    assert ({"gain", "shift"} <= quantities) == arm.startswith("nafnet") and ("feature_radius" in quantities) == (arm in ("r0", "r1reduced"))
    status = json.loads((run / "evaluation_status.json").read_text())
    assert status["status"] == "COMPLETED" and status["sha256"]["diagnostics.csv"] == _file_hash(run / "diagnostics.csv")


@needs_analysis_script
def test_metric_table_is_accepted_by_the_frozen_analysis_script(data, tmp_path, device):
    analysis = pilot_registry.load_analysis(ANALYSIS_SCRIPT)
    config = load_config(_write(tmp_path / "config.yaml", _small(design.run_config("mayo_ldct_abdomen", "lnunet", 4002), data["mayo_ldct_abdomen"])))
    run = tmp_path / "run"
    train(config, run, device=device)
    evaluate(config, run, device=device)
    frame = analysis._read_csv(run / "metrics__mayo_ldct_abdomen.csv")
    spec = {**analysis.DATASETS["mayo_ldct_abdomen"], "units": 3, "rows": len(frame)}
    assert analysis.check_metrics(frame, spec, "test") == []
    measures, summary = analysis.run_measures(frame, spec, None)
    assert len(measures) == 3 and math.isfinite(summary["loss_psnr"])
    # the restored image handed to the task-relevant measures: 8-bit codes of the evaluated prediction
    manifest = pd.read_parquet(data["mayo_ldct_abdomen"]["test"]).sort_values("source_unit_id").reset_index(drop=True)
    row = manifest.iloc[0]
    source = decode_verified(Path(data["mayo_ldct_abdomen"]["root"]) / row["source_relpath"], row["source_sha256"])
    target = decode_verified(Path(data["mayo_ldct_abdomen"]["root"]) / row["target_relpath"], row["target_sha256"])
    restored = restorer(config, run, device)(source[..., 0])
    assert restored.dtype == np.uint8 and restored.shape == source.shape[:2]
    stored_psnr = float(frame.loc[frame["source_unit_id"] == row["source_unit_id"], "psnr_db"].iloc[0])
    mse = float(np.mean((restored.astype(np.float64) - target[..., 0].astype(np.float64)) ** 2)) / 255.0**2
    assert abs(10.0 * math.log10(1.0 / mse) - stored_psnr) <= 0.05  # equal up to the rounding to 8 bits
    # the design of this code and the frozen script agree on arms, seeds, datasets, candidates and level names
    assert tuple(PILOT_ARMS) == analysis.ARMS and design.SEEDS == analysis.SEEDS and set(design.DATASETS) == set(analysis.DATASETS)
    assert design.LR_CANDIDATES == analysis.LR_CANDIDATES and set(design.LR_EXTENSION) == set(analysis.LR_EXTENSION.values())
    assert set(design.EXTERNAL) == set(analysis.EXTERNAL)
    assert all(entry["train_dataset"] == analysis.EXTERNAL[name]["train_dataset"] for name, entry in design.EXTERNAL.items())
    assert analysis.UPDATE_BUDGET == 100_000 and analysis.AUGMENTATION_SIGMA_MAX == PILOT_ARMS["nafnetaug"][1]


def test_continued_run_equals_an_uninterrupted_one_with_augmentation_noise(data, tmp_path):
    """CPU, an arm with Gaussian input noise: stop after the saved state of update 2, continue, compare the hashes."""

    content = _small(design.run_config("mayo_ldct_abdomen", "nafnetaug", 4003), data["mayo_ldct_abdomen"])
    config = load_config(_write(tmp_path / "config.yaml", content))
    device = torch.device("cpu")
    train(config, tmp_path / "whole", device=device)
    assert train(config, tmp_path / "parts", device=device, max_updates=3) == 0  # state saved at update 2, stopped at 3
    assert json.loads((tmp_path / "parts" / "training_status.json").read_text())["status"] == "PARTIAL"
    train(config, tmp_path / "parts", device=device)
    whole = json.loads((tmp_path / "whole" / "run.json").read_text())["checkpoints"]["4"]
    parts = json.loads((tmp_path / "parts" / "run.json").read_text())
    assert parts["segments"][-1]["from_update"] == 2 and parts["checkpoints"]["4"] == {**whole, "optimizers": parts["checkpoints"]["4"]["optimizers"]}


def test_tuning_run_is_scored_on_the_validation_partition(data, tmp_path, device):
    content = _small(design.tuning_config("ct2xr_bone", "lnunet", 3.0), data["ct2xr_bone"], updates=(1, 1))
    config = load_config(_write(tmp_path / "config.yaml", content))
    assert config.seed == 4000 and config.recipe.learning_rate_generator == pytest.approx(6e-4) and config.pilot.kind == "tuning"
    run = tmp_path / "tuning" / "ct2xr_bone" / "lnunet" / "lr3"
    train(config, run, device=device)
    evaluate(config, run, device=device)
    score = json.loads((run / "validation_score.json").read_text())
    assert (score["train_dataset"], score["arm"], score["multiplier"], score["validation_images"], score["validation_units"]) == ("ct2xr_bone", "lnunet", 3.0, 3, 3)
    # recomputed: mean over the validation images (one per unit) of the PSNR of the tiled prediction
    manifest = pd.read_parquet(data["ct2xr_bone"]["train"])
    rows = manifest[manifest["partition"] == "validation"]
    apply = make_apply(load_generator(config, run / "checkpoints" / "step_0000002" / "generator_ema.npz", device), device)
    values = []
    for row in rows.itertuples():
        source = decode_verified(Path(data["ct2xr_bone"]["root"]) / row.source_relpath, row.source_sha256).astype(np.float32) / np.float32(255.0)
        target = decode_verified(Path(data["ct2xr_bone"]["root"]) / row.target_relpath, row.target_sha256).astype(np.float32) / np.float32(255.0)
        prediction, _ = tiled_inference(source, apply, TilingSpec(32, 16, 4))
        values.append(10.0 * math.log10(1.0 / float(np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2))))
    assert abs(score["validation_psnr_db"] - float(np.mean(values))) <= 1e-5
    assert not list(run.glob("metrics__*.csv"))  # no test image is read for a tuning run


# ---- registries and the selection rule ---------------------------------------------------------------------
def _score(root: Path, dataset: str, arm: str, multiplier: float, psnr: float | None) -> None:
    folder = root / "tuning" / dataset / arm / f"lr{design.multiplier_label(multiplier)}"
    folder.mkdir(parents=True, exist_ok=True)
    if psnr is None:
        (folder / "FAILED").write_text("stage=train rc=3\n")
    else:
        (folder / "validation_score.json").write_text(json.dumps({"train_dataset": dataset, "arm": arm, "multiplier": multiplier,
                                                                  "validation_psnr_db": psnr, "gpu_hours": 0.5}))


@needs_analysis_script
def test_registry_selection_and_registration(tmp_path, monkeypatch):
    analysis = pilot_registry.load_analysis(ANALYSIS_SCRIPT)
    root = tmp_path / "pool"
    smoke = tmp_path / "smoke.json"
    smoke.write_text(json.dumps({"results": [{"dataset": "m4raw_denoise", "arm": "r1reduced", "smoke": {"passed": False}},
                                             {"dataset": "m4raw_denoise", "arm": "r0", "smoke": {"passed": True}}]}))
    monkeypatch.setattr(design, "PREPARED", str(tmp_path / "prepared"))  # no manifest exists there yet
    pilot_registry.init(root, ANALYSIS_SCRIPT, [smoke], {})
    registry = pilot_registry.read_registry(root / "runs")
    assert list(registry.columns) == list(pilot_registry.REGISTRY_COLUMNS) and len(registry) == 200
    invalid = registry[registry["status"] == "invalid"]
    assert len(invalid) == 5 and set(invalid["arm"]) == {"r1reduced"} and set(invalid["train_dataset"]) == {"m4raw_denoise"}
    assert (registry["status"] != "invalid").sum() == 195 and set(registry["status"]) == {"planned", "invalid"}
    items = pd.read_csv(root / "runs" / "evaluation_registry.csv", dtype=str, keep_default_na=False)
    assert set(items["item"]) == set(analysis.OPTIONAL_ITEMS) and set(items["status"]) == {"not_available"}
    with pytest.raises(SystemExit):
        pilot_registry.init(root, ANALYSIS_SCRIPT, [], {})  # written once

    assert pilot_registry.select(root, ANALYSIS_SCRIPT) == "WAITING"
    # scores: multiplier 1 is best everywhere, except
    #   ct2xr family F: the mean over its two arms prefers 3 although nafnet alone prefers 1 -> one further candidate (10)
    #   ct2xr family U: a tie between 0.3 and 1 on the family mean -> the smaller rate, 0.3 -> one further candidate (0.1)
    #   abdomen family L: lnunet diverged at 3 (no score)
    for dataset in design.DATASETS:
        for arm in PILOT_ARMS:
            for multiplier, psnr in zip(design.LR_CANDIDATES, (30.0, 31.0, 30.5)):
                if (dataset, arm) == ("m4raw_denoise", "r1reduced"):
                    continue
                if (dataset, arm, multiplier) == ("ct2xr_bone", "nafnetscal", 3.0):
                    psnr = 33.0
                if (dataset, arm) in (("ct2xr_bone", "innorm"), ("ct2xr_bone", "innormscal")) and multiplier == 0.3:
                    psnr = 31.0
                if (dataset, arm, multiplier) == ("mayo_ldct_abdomen", "lnunet", 3.0):
                    psnr = None
                _score(root, dataset, arm, multiplier, psnr)
    assert pilot_registry.select(root, ANALYSIS_SCRIPT) == "EXTENSION"
    requested = set((root / "tuning_extension_ids.txt").read_text().split())
    assert requested == {"tune__ct2xr_bone__nafnet__lr10", "tune__ct2xr_bone__nafnetscal__lr10", "tune__ct2xr_bone__innorm__lr0.1", "tune__ct2xr_bone__innormscal__lr0.1"}
    assert pilot_registry.select(root, ANALYSIS_SCRIPT) == "WAITING"  # the further candidates are not scored yet
    for arm, multiplier, psnr in (("nafnet", 10.0, 20.0), ("nafnetscal", 10.0, 21.0), ("innorm", 0.1, 32.0), ("innormscal", 0.1, 32.0)):
        _score(root, "ct2xr_bone", arm, multiplier, psnr)
    assert pilot_registry.select(root, ANALYSIS_SCRIPT) == "SELECTED"
    selected = pd.read_csv(root / "lr_selected.csv").set_index(["train_dataset", "family"])["multiplier"].to_dict()
    assert selected[("ct2xr_bone", "F")] == 3.0 and selected[("ct2xr_bone", "U")] == 0.1 and selected[("mayo_ldct_abdomen", "L")] == 1.0
    assert selected[("m4raw_denoise", "H")] == 1.0 and len(selected) == 20
    assert all(value == 1.0 for key, value in selected.items() if key not in (("ct2xr_bone", "F"), ("ct2xr_bone", "U")))
    table = pd.read_csv(root / "runs" / "lr_selection.csv")
    assert list(table.columns) == ["train_dataset", "arm", "multiplier", "validation_psnr_db", "gpu_hours"]
    assert len(table) == 3 * 39 + 4 and float(table["validation_psnr_db"].min()) == -math.inf
    # the frozen script reads the same selection from the table
    for (dataset, family), value in selected.items():
        group = table[(table["train_dataset"] == dataset) & (table["arm"].isin(analysis.LR_FAMILIES[family]))]
        assert analysis.selected_multiplier(group) == value

    # registration: configurations with the selected multiplier, their hashes in the registry
    with pytest.raises(SystemExit):
        pilot_registry.register(root)  # the manifests do not exist
    for dataset in design.DATASETS:
        for kind in ("train", "test"):
            path = tmp_path / "prepared" / dataset / "manifests" / f"{dataset}_splitA_{kind}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
    for name in design.EXTERNAL:
        (tmp_path / "prepared" / name / "manifests").mkdir(parents=True)
        (tmp_path / "prepared" / name / "manifests" / f"{name}_test.parquet").write_bytes(b"")
    pilot_registry.register(root)
    registry = pilot_registry.read_registry(root / "runs")
    assert (registry["config_sha256"] != "").sum() == 195 and (root / "REGISTERED").is_file()

    # evaluation items known before a run exists: external sets from their manifests, task measures from the
    # feasibility record by the rule of the protocol, a recorded decision in place of a derived row
    ct = {"criteria_met": True, "structures_kept": ["liver", "aorta"]}
    radiograph = {"score_of_the_input_trained": 0.0, "score_of_the_input_hardest": 0.014}
    summary = {
        "mayo_ldct_abdomen": {"model_ran_on_all_reference_volumes": True, "versions": {"totalsegmentator": "2.18.0"},
                              "dice_against_reference_hu": ct, "dice_against_reference_view": ct},
        "mayo_ldct_chest": {"model_ran_on_all_reference_volumes": True, "dice_against_reference_hu": ct,
                            "dice_against_reference_view": {"criteria_met": False, "structures_kept": ["heart"]}},
        "m4raw_denoise": {"model_ran_on_all_reference_volumes": True, "criteria_met": True, "structures_kept": ["thalamus"]},
        "radiographs": [{"set": "jsrt_bone_anchor", "bone_image": "clean radiograph minus reference", "criteria_met": False, **radiograph},
                        {"set": "ct2xr_bone", "bone_image": "the dataset's bone component", "criteria_met": True, **radiograph},
                        {"set": "ct2xr_bone", "bone_image": "clean radiograph minus reference", "criteria_met": False, **radiograph}],
    }
    feasibility = tmp_path / "summary.json"
    feasibility.write_text(json.dumps(summary))
    items = pd.read_csv(root / "runs" / "evaluation_registry.csv", dtype=str, keep_default_na=False)
    items.loc[items["item"] == "lr_selection", ["status", "reason"]] = ["available", ""]
    items.to_csv(root / "runs" / "evaluation_registry.csv", index=False)
    derived = pilot_registry.write_items(root, analysis, feasibility, {"task:m4raw_denoise": "SynthSeg 1.0"}, {}).set_index("item")
    assert derived.loc["task:ct2xr_bone", "status"] == "available"  # the rule as written, with the protocol's bone image
    decision = ("not_available", "decision of the project owner: not used on radiographs")
    items = pilot_registry.write_items(root, analysis, feasibility, {"task:m4raw_denoise": "SynthSeg 1.0"}, {"task:ct2xr_bone": decision}).set_index("item")
    assert list(items.index) == list(analysis.OPTIONAL_ITEMS)
    empty = hashlib.sha256(b"").hexdigest()
    assert all(items.loc[f"external:{name}", "status"] == "available" and empty in items.loc[f"external:{name}", "reason"] for name in design.EXTERNAL)
    assert items.loc["task:mayo_ldct_abdomen", "status"] == "available"
    assert "structures: aorta, liver" in items.loc["task:mayo_ldct_abdomen", "reason"] and "totalsegmentator 2.18.0" in items.loc["task:mayo_ldct_abdomen", "reason"]
    assert items.loc["task:mayo_ldct_chest", "status"] == "not_available"
    assert items.loc["task:m4raw_denoise", "status"] == "available" and items.loc["task:m4raw_denoise", "reason"].endswith("tool: SynthSeg 1.0")
    assert items.loc["task:jsrt_bone_anchor", "status"] == "not_available" and "0.014" in items.loc["task:jsrt_bone_anchor", "reason"]
    assert items.loc["task:szch_des", "status"] == "not_available" and tuple(items.loc["task:ct2xr_bone"]) == decision
    assert all(items.loc[f"task:{name}", "status"] == "not_available" and "planned" in items.loc[f"task:{name}", "reason"] for name in pilot_registry.NO_TASK_MEASURE)
    assert items.loc["lr_selection", "status"] == "available" and items.loc["diagnostics", "reason"] == "not produced yet"
    with pytest.raises(SystemExit):
        pilot_registry.write_items(root, analysis, feasibility, {}, {"task:unknown": decision})
    with pytest.raises(SystemExit):
        pilot_registry.write_items(root, analysis, feasibility, {}, {"task:szch_des": ("not_available", " ")})
    config = load_config(root / "registered" / "ct2xr_bone__nafnetscalaug__seed4004.yaml")
    assert config.pilot.learning_rate_multiplier == 1.0 and [entry.name for entry in config.pilot.test_sets] == ["ct2xr_bone", "jsrt_bone_anchor", "szch_des"]
    assert [entry.dataset for entry in config.pilot.test_sets] == ["ct2xr_bone", "jsrt_bone", "szch_des"]
    config = load_config(root / "registered" / "ct2xr_bone__nafnet__seed4002.yaml")
    assert config.pilot.learning_rate_multiplier == 3.0 and config.recipe.learning_rate_discriminator == pytest.approx(6e-4)
    assert pilot_registry.verify(root, "ct2xr_bone__nafnet__seed4002") and not pilot_registry.verify(root, "m4raw_denoise__r1reduced__seed4001")
    assert len({*registry["config_sha256"]} - {""}) == 195  # every run has its own configuration

    # the queue's records
    run = root / "runs" / "ct2xr_bone" / "nafnet" / "seed4002"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"config_sha256": "another"}))
    with pytest.raises(SystemExit):
        pilot_registry.set_status(root, "ct2xr_bone", "nafnet", 4002, "completed", "")
    (run / "run.json").write_text(json.dumps({"config_sha256": config.hash()}))
    pilot_registry.set_status(root, "ct2xr_bone", "nafnet", 4002, "completed", "")
    pilot_registry.set_status(root, "ct2xr_bone", "nafnet", 4003, "invalid", "training stopped: non-finite value")
    with pytest.raises(SystemExit):
        pilot_registry.set_status(root, "ct2xr_bone", "nafnet", 4004, "invalid", "")
    registry = pilot_registry.read_registry(root / "runs").set_index(["train_dataset", "arm", "seed"])
    assert registry.loc[("ct2xr_bone", "nafnet", "4002"), "status"] == "completed"
    assert registry.loc[("ct2xr_bone", "nafnet", "4003"), "reason"].startswith("training stopped")
    runs, items, problems = analysis.read_registries(root / "runs")
    assert len(runs) == 200 and not any("listed twice" in p or "not planned" in p or "not in the registry" in p for p in problems)


def test_every_run_configuration_names_the_test_sets_of_its_dataset(pilot_configs):
    expected = {"mayo_ldct_abdomen": ["mayo_ldct_abdomen"], "mayo_ldct_chest": ["mayo_ldct_chest", "lodopab_ct_external"],
                "m4raw_denoise": ["m4raw_denoise", "fastmri_knee_external"], "ct2xr_bone": ["ct2xr_bone", "jsrt_bone_anchor", "szch_des"]}
    hashes = set()
    for dataset in design.DATASETS:
        for arm in PILOT_ARMS:
            for seed in design.SEEDS:
                config = load_config(pilot_configs / "runs" / f"{design.run_id(dataset, arm, seed)}.yaml")
                assert [entry.name for entry in config.pilot.test_sets] == expected[dataset]
                assert (config.arm, config.seed, config.data.dataset, config.pilot.kind, config.pilot.quarter_turns) == (arm, seed, dataset, "run", False)
                assert config.recipe.batch_size == config.recipe.microbatch_size == 8 and config.recipe.total_updates == 100_000
                assert config.checkpoint_steps() == (0, 5000, 10000, 25000, 50000, 75000, 100000)
                hashes.add(config.hash())
    assert len(hashes) == 200


def test_only_executed_trials_and_selected_rates_are_written(pilot_configs):
    trials = list((pilot_configs / "tuning").glob("*.yaml"))
    assert len(trials) == 146
    assert len(list((pilot_configs / "runs").glob("*.yaml"))) == 200
    for path in trials:
        config = load_config(path)
        assert config.seed == 4000 and config.checkpoint_steps() == (20000,)

    # T6 reports the rates in the actual run records, independently of selection in T9.
    compute = pd.read_csv(ROOT.parent / "results/fixed_analysis/T6_compute.csv")
    rates = compute.set_index(["train_dataset", "arm"])["learning_rate_multipliers"]
    for path in (pilot_configs / "runs").glob("*.yaml"):
        config = load_config(path)
        assert config.pilot.learning_rate_multiplier == rates.loc[config.data.dataset, config.arm]
