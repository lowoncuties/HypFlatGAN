"""Two independent checks of each function of `data.task_stage`, the stage on synthetic test sets, and the
acceptance of its tables by the frozen analysis script.

V1: first principles (the definition on cases with a known answer).
V2: an independent re-derivation (explicit loops, a regular expression, the csv module, pandas, the level
    parser and the table reader of the analysis script).
"""

import csv
import io
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from data import task_stage as ts
from data.task_measures import bone_score

# the frozen analysis script: next to the code, or the copy named by WCH_ANALYSIS (the queue's `ANALYSIS`)
ANALYSIS = Path(os.environ.get("WCH_ANALYSIS") or Path(__file__).resolve().parents[3] / "pilot" / "analyse_pilot.py")
ALL_LEVELS = sorted({level for spec in ts.TEST_SETS.values() for level in spec["levels"]})


def _analysis():
    pytest.importorskip("pandas")
    if not ANALYSIS.is_file():
        pytest.skip("the analysis script is not next to the code")
    sys.path.insert(0, str(ANALYSIS.parent))
    sys.dont_write_bytecode = True
    import analyse_pilot

    return analyse_pilot


def _run(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"] + [str(a) for a in argv])
    ts.main()


# ----------------------------------------------------------------------------- level names


def test_level_number_v1_definition():
    assert ts.level_number("alpha_1") == 1.0 and ts.level_number("alpha_1.5") == 1.5 and ts.level_number("alpha_3") == 3.0
    assert ts.level_number("noise_x1") == 1.0 and ts.level_number("noise_x1.25") == 1.25
    assert ts.level_number("dose_1") == 1.0 and ts.level_number("dose_0.003") == 0.003
    for bad in ("alpha", "level_2", "noise_", "x_1"):
        with pytest.raises(ValueError):
            ts.level_number(bad)


def test_level_number_v2_equals_the_parser_of_the_analysis_script_and_its_level_lists():
    analysis = _analysis()
    for level in ALL_LEVELS:
        assert ts.level_number(level) == analysis.level_factor(level)
    # the levels of the stage are the trained level and the harder levels of the analysis script, in its order
    for name, spec in ts.TEST_SETS.items():
        fixed = analysis.DATASETS[name]
        assert spec["levels"] == (fixed["trained"], *fixed["harder"])


# ----------------------------------------------------------------------------- structure list of the registry

ROW = ("feasible by the rule of protocol section 5 (summary.json, SHA-256 930231d3bcac1c25); structures: aorta, "
       "kidney_left, kidney_right, liver, pancreas, spleen; nnunetv2 2.8.1; numpy 2.4.6; tool: TotalSegmentator 2.18.0")


def test_registry_structures_v1_definition():
    assert ts.registry_structures(ROW) == ("aorta", "kidney_left", "kidney_right", "liver", "pancreas", "spleen")
    assert ts.registry_structures("x; structures: caudate , putamen") == ("caudate", "putamen")
    assert set(ts.registry_structures(ROW)) == set(ts.CT_STRUCTURES["mayo_ldct_abdomen"])
    for bad in ("no list here", "structures: ; tool", "structures: a, a; tool"):
        with pytest.raises(ValueError):
            ts.registry_structures(bad)


def test_registry_structures_v2_regular_expression():
    for text in (ROW, "a; structures: lung_upper_lobe_left, heart, trachea; tool: x", "structures: one"):
        expected = tuple(re.findall(r"[a-z_]+", re.search(r"structures:([^;]*)", text).group(1)))
        assert ts.registry_structures(text) == expected


# ----------------------------------------------------------------------------- Dice per structure and its mean


def test_structure_dice_v1_known_overlaps_and_mean():
    reference = np.zeros((4, 4, 4), dtype=np.uint8)
    labels = np.zeros_like(reference)
    reference[0] = 5            # structure a: 16 voxels
    labels[0, :2] = 5           # 8 of them found: Dice 2 * 8 / 24
    reference[1] = 7            # structure b, two labels: 7 and 9
    reference[2, 0] = 9
    labels[1] = 9               # the two labels are merged: 16 shared of 16 and 20
    structures = {"a": (5,), "b": (7, 9), "c": (11,), "d": (3,)}
    labels[3, 0] = 3            # d is found in the labels only: Dice 0; c is absent from both: NaN
    values = ts.structure_dice(labels, reference, structures)
    assert abs(values["a"] - 16 / 24) < 1e-15 and abs(values["b"] - 32 / 36) < 1e-15
    assert values["d"] == 0.0 and np.isnan(values["c"])
    assert abs(ts.mean_dice(values) - (16 / 24 + 32 / 36 + 0.0) / 3) < 1e-15        # the absent structure is left out
    assert np.isnan(ts.mean_dice({"c": float("nan")}))


def test_structure_dice_v2_counted_voxel_by_voxel():
    rng = np.random.default_rng(0)
    labels, reference = rng.integers(0, 6, (6, 5, 4)), rng.integers(0, 6, (6, 5, 4))
    structures = {"one": (1,), "pair": (2, 3), "other": (5,)}
    values = ts.structure_dice(labels, reference, structures)
    total = 0.0
    for name, ids in structures.items():
        both = first = second = 0
        for a, b in zip(labels.ravel().tolist(), reference.ravel().tolist()):
            first += a in ids
            second += b in ids
            both += (a in ids) and (b in ids)
        assert abs(values[name] - 2 * both / (first + second)) < 1e-15
        total += 2 * both / (first + second)
    assert abs(ts.mean_dice(values) - total / 3) < 1e-15


# ----------------------------------------------------------------------------- rows of the table


def test_unit_rows_v1_mean_per_unit_and_level_in_level_order():
    rows = ts.unit_rows([("p2", "alpha_3", 0.2), ("p1", "alpha_1.5", 0.5), ("p1", "alpha_1", 0.9), ("p1", "alpha_1", 0.7),
                         ("p2", "alpha_1", 1.0)])
    assert rows == [{"patient_id": "p1", "level": "alpha_1", "value": 0.8},
                    {"patient_id": "p1", "level": "alpha_1.5", "value": 0.5},
                    {"patient_id": "p2", "level": "alpha_1", "value": 1.0},
                    {"patient_id": "p2", "level": "alpha_3", "value": 0.2}]
    ordered = ts.unit_rows([("u", level, 0.5) for level in ("dose_0.003", "dose_1", "dose_0.03")])
    assert [r["level"] for r in ordered] == ["dose_0.003", "dose_0.03", "dose_1"]          # by the number in the name


def test_unit_rows_v2_group_means_of_pandas():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1)
    records = [(f"u{rng.integers(4)}", str(rng.choice(["noise_x1", "noise_x2", "noise_x3"])), float(rng.random()))
               for _ in range(200)]
    expected = pd.DataFrame(records, columns=["patient_id", "level", "value"]).groupby(["patient_id", "level"])["value"].mean()
    rows = ts.unit_rows(records)
    assert len(rows) == len(expected)
    for row in rows:
        assert abs(row["value"] - expected[(row["patient_id"], row["level"])]) < 1e-12


def test_check_rows_v1_and_v2_complete_grid_only():
    units, levels = ["a", "b", "c"], ("alpha_1", "alpha_2")
    full = [{"patient_id": u, "level": level, "value": 0.5} for u in units for level in levels]
    ts.check_rows(full, units, levels)
    ts.check_rows([dict(r, value=-0.3) for r in full], units, levels)             # a bone score may be negative
    for broken in (full[:-1], full + [full[0]], [dict(full[0], value=float("nan"))] + full[1:],
                   [dict(full[0], value=1.2)] + full[1:], [dict(full[0], level="alpha_3")] + full[1:]):
        with pytest.raises(ValueError):
            ts.check_rows(broken, units, levels)
    # V2: every subset of the grid other than the grid itself is refused
    grid = list(itertools.product(units, levels))
    for size in range(len(grid)):
        for subset in itertools.islice(itertools.combinations(grid, size), 5):
            with pytest.raises(ValueError):
                ts.check_rows([{"patient_id": u, "level": level, "value": 0.1} for u, level in subset], units, levels)


def test_table_text_v1_exact_text_and_exact_values():
    rows = [{"patient_id": "L004", "level": "alpha_1", "value": 0.1 + 0.2}, {"patient_id": "L004", "level": "alpha_3", "value": 1 / 3}]
    text = ts.table_text(rows)
    assert text == "patient_id,level,value\nL004,alpha_1,0.30000000000000004\nL004,alpha_3,0.3333333333333333\n"
    with pytest.raises(ValueError):
        ts.table_text([{"patient_id": "a,b", "level": "alpha_1", "value": 0.5}])


def test_table_text_v2_read_back_by_the_csv_module_and_by_the_analysis_script(tmp_path):
    rng = np.random.default_rng(2)
    units = ["2022101101", "0007", "P692"]                      # names that look like numbers must stay text
    levels = ("noise_x1", "noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3")
    rows = ts.unit_rows([(u, level, float(rng.random())) for u in units for level in levels])
    text = ts.table_text(rows)
    back = list(csv.DictReader(io.StringIO(text)))
    assert [(r["patient_id"], r["level"], float(r["value"])) for r in back] == [(r["patient_id"], r["level"], r["value"]) for r in rows]
    analysis = _analysis()
    (tmp_path / "task__m4raw_denoise.csv").write_text(text)
    frame = analysis._read_csv(tmp_path / "task__m4raw_denoise.csv")
    assert list(frame.columns) == ["patient_id", "level", "value"] and frame["patient_id"].tolist() == [r["patient_id"] for r in rows]
    # the reader of the analysis script may differ from the written value in the last binary digit
    assert np.allclose(frame["value"].to_numpy(), [r["value"] for r in rows], rtol=1e-14, atol=0.0)
    wide = frame.groupby(["patient_id", "level"])["value"].mean().unstack("level")           # as in `run_measures`
    spec = analysis.DATASETS["m4raw_denoise"]
    for unit in units:
        own = {r["level"]: r["value"] for r in rows if r["patient_id"] == unit}
        assert abs(wide.loc[unit, spec["trained"]] - own["noise_x1"]) < 1e-14
        assert abs(wide.loc[unit, list(spec["harder"])].mean() - np.mean([own[v] for v in levels[1:]])) < 1e-14


def test_xr_item_order_v1_and_v2():
    levels = ts.TEST_SETS["ct2xr_bone"]["levels"]
    rows = [(level, replicate) for level in levels[1:] for replicate in (1, 0)] + [("dose_1", 0)]
    ordered = ts.xr_item_order(levels, rows[::-1])
    assert ordered[0] == ("dose_1", 0) and ordered[1:3] == [("dose_0.3", 0), ("dose_0.3", 1)] and len(ordered) == 11
    # V2: the order is that of decreasing dose, then of the realization, found by an ordinary sort on numbers
    assert ordered == sorted(rows, key=lambda r: (-float(r[0].split("_")[1]), r[1]))
    assert ts.xr_item_order(levels, rows + [("dose_2", 0)]) == ordered                       # other levels are not used
    with pytest.raises(ValueError):
        ts.xr_item_order(levels, rows[:-1])
    with pytest.raises(ValueError):
        ts.xr_item_order(levels, rows + [("dose_1", 0)])


# ----------------------------------------------------------------------------- CT inputs


def test_ct_task_inputs_v1_levels_are_scaled_residuals_in_the_window():
    from data.prep_common import to_uint8, window_to_unit

    rng = np.random.default_rng(3)
    full = rng.uniform(-1500.0, 400.0, (3, 8, 8))
    low = full + rng.normal(0.0, 60.0, full.shape)
    window, levels = (-1350.0, 150.0), ("alpha_1", "alpha_1.5", "alpha_2", "alpha_3")
    stacks = ts.ct_task_inputs(full, low, window, levels)
    assert set(stacks) == {"reference", *levels} and all(v.dtype == np.uint8 and v.shape == full.shape for v in stacks.values())
    assert np.array_equal(stacks["reference"], to_uint8(window_to_unit(full, *window)))
    assert np.array_equal(stacks["alpha_1"], to_uint8(window_to_unit(low, *window)))
    for level, alpha in (("alpha_1.5", 1.5), ("alpha_2", 2.0), ("alpha_3", 3.0)):
        assert np.array_equal(stacks[level], to_uint8(window_to_unit(full + alpha * (low - full), *window)))
    assert np.array_equal(ts.ct_task_inputs(full, full, window, levels)["alpha_3"], stacks["reference"])    # no residual


def test_ct_task_inputs_v2_pixel_by_pixel_with_python_arithmetic():
    rng = np.random.default_rng(4)
    full = rng.uniform(-400.0, 500.0, (2, 3, 4))
    low = full + rng.normal(0.0, 40.0, full.shape)
    low_w, high_w = -160.0, 240.0
    stacks = ts.ct_task_inputs(full, low, (low_w, high_w), ("alpha_1", "alpha_2"))
    for name, alpha in (("reference", 0.0), ("alpha_1", 1.0), ("alpha_2", 2.0)):
        for index in np.ndindex(full.shape):
            f, l = float(full[index]), float(low[index])
            hu = f if alpha == 0.0 else l if alpha == 1.0 else f + alpha * (l - f)
            unit = min(1.0, max(0.0, (hu - low_w) / (high_w - low_w)))
            assert int(stacks[name][index]) == round(unit * 255.0)            # round half to even, as numpy.rint
    assert stacks["reference"].min() == 0 and stacks["reference"].max() == 255          # both ends of the window are reached


# ----------------------------------------------------------------------------- the stage on synthetic test sets


def _png(path, array):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").save(path)


def test_radiograph_stage_on_a_synthetic_set_with_the_identity_as_restorer(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from data.prep_common import write_manifest

    rng = np.random.default_rng(5)
    prepared, raw, cache, work, out = (tmp_path / n for n in ("prepared", "raw", "cache", "work", "run"))
    levels = ts.TEST_SETS["ct2xr_bone"]["levels"]
    rows, truth, bones = [], {}, []
    for unit in ("pat_b", "pat_a"):
        soft = rng.integers(40, 180, (32, 32)).astype(np.uint8)
        bone = rng.integers(0, 60, (32, 32)).astype(np.uint8)
        _png(prepared / "ct2xr_bone" / "data" / f"clean/{unit}_soft.png", soft)
        buffer = io.BytesIO()
        from PIL import Image

        Image.fromarray(bone, mode="L").save(buffer, format="PNG")
        bones.append({"volume_name": f"{unit}_vol_x_y", "bone_translated": {"bytes": buffer.getvalue(), "path": None}})
        for level in levels:
            for replicate in ((0,) if level == "dose_1" else (0, 1)):
                image = np.clip(soft + 0.5 * bone + rng.normal(0, 3, soft.shape), 0, 255).astype(np.uint8)
                rel = f"degraded/{unit}_{level}_r{replicate}.png"
                _png(prepared / "ct2xr_bone" / "data" / rel, image)
                rows.append({"dataset": "ct2xr_bone", "source_unit_id": f"{unit}__{level}_r{replicate}", "patient_id": unit,
                             "volume_id": f"{unit}_vol_x_y", "source_relpath": rel, "target_relpath": f"clean/{unit}_soft.png",
                             "source_sha256": "", "target_sha256": "", "partition": "test", "level": level, "replicate": replicate})
                truth.setdefault((unit, level), []).append(bone_score(image.astype(float), soft.astype(float), bone.astype(float)))
    write_manifest(rows, prepared / "ct2xr_bone" / "manifests" / "ct2xr_bone_splitA_test.parquet")
    (raw / "ct2xr" / "data").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(bones), raw / "ct2xr" / "data" / "train-00000-of-00001.parquet")
    common = ["--test-set", "ct2xr_bone", "--cache", cache]
    _run(["cache", *common, "--prepared-root", prepared, "--raw-root", raw], monkeypatch)
    _run(["restore", *common, "--work", work, "--identity"], monkeypatch)
    _run(["score", *common, "--work", work, "--out", out, "--stage-version", "test", "--tool", "bone score"], monkeypatch)
    assert sorted(p.name for p in out.iterdir()) == ["task__ct2xr_bone.csv", ts.STATUS_NAME]      # nothing else in the run folder
    frame = pd.read_csv(out / "task__ct2xr_bone.csv", dtype={"patient_id": str})
    assert list(frame.columns) == ["patient_id", "level", "value"] and len(frame) == 2 * len(levels)
    for record in frame.to_dict("records"):
        assert abs(record["value"] - np.mean(truth[(record["patient_id"], record["level"])])) < 1e-12
    status = json.loads((out / ts.STATUS_NAME).read_text())
    assert status["status"] == "COMPLETED" and status["rows"] == 12 and status["sha256"] == ts.sha256_file(out / "task__ct2xr_bone.csv")
    # a second call restores nothing again and gives the same table
    before = (out / "task__ct2xr_bone.csv").read_bytes()
    _run(["restore", *common, "--work", work, "--identity"], monkeypatch)
    assert json.loads((work / "restore.json").read_text())["restored_now"] == 0
    _run(["score", *common, "--work", work, "--out", out], monkeypatch)
    assert (out / "task__ct2xr_bone.csv").read_bytes() == before
    # the frozen analysis script reads the table and takes the trained level and the mean over the harder levels
    analysis = _analysis()
    task = analysis._read_csv(out / "task__ct2xr_bone.csv")
    spec = analysis.DATASETS["ct2xr_bone"]
    wide = task.groupby(["patient_id", "level"])["value"].mean().unstack("level")
    for unit in ("pat_a", "pat_b"):
        assert abs(wide.loc[unit, spec["trained"]] - np.mean(truth[(unit, "dose_1")])) < 1e-12
        assert abs(wide.loc[unit, list(spec["harder"])].mean() - np.mean([np.mean(truth[(unit, v)]) for v in levels[1:]])) < 1e-12


def test_mri_stage_on_synthetic_label_maps(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    nib = pytest.importorskip("nibabel")
    rng = np.random.default_rng(6)
    cache, work, out = tmp_path / "cache", tmp_path / "work", tmp_path / "run"
    levels = ts.TEST_SETS["m4raw_denoise"]["levels"]
    record = {"kind": "mri", "test_set": "m4raw_denoise", "levels": list(levels), "units": ["s1", "s2"],
              "volumes": {"s1": ["s1_T1", "s1_T2"], "s2": ["s2_T1"]}, "manifest_sha256": "x"}
    (cache / "m4raw_denoise").mkdir(parents=True)
    (cache / "m4raw_denoise" / "cache.json").write_text(json.dumps(record))
    choices = np.array([0, 2, 41, 3, 42, 4, 43, 10, 49, 11, 50, 12, 51, 24])
    maps, truth = {}, {}
    save = lambda path, array: (path.parent.mkdir(parents=True, exist_ok=True), nib.save(nib.Nifti1Image(array.astype(np.int32), np.eye(4)), path))
    for unit, volumes in record["volumes"].items():
        for volume in volumes:
            maps[volume] = rng.choice(choices, (12, 12, 6))
            save(cache / "m4raw_denoise" / "reference_masks" / f"{volume}_synthseg.nii.gz", maps[volume])
            for level in levels:
                flip = rng.random(maps[volume].shape) < 0.1 * ts.level_number(level)
                labels = np.where(flip, rng.choice(choices, maps[volume].shape), maps[volume])
                save(work / "labels" / f"{volume}__{level}_synthseg.nii.gz", labels)
                for ids in ts.MRI_STRUCTURES.values():
                    a, b = np.isin(labels, ids), np.isin(maps[volume], ids)
                    truth.setdefault((unit, level), []).append(2.0 * (a & b).sum() / (a.sum() + b.sum()))
    _run(["score", "--test-set", "m4raw_denoise", "--cache", cache, "--work", work, "--out", out,
          "--structures", *ts.MRI_STRUCTURES], monkeypatch)
    frame = pd.read_csv(out / "task__m4raw_denoise.csv", dtype={"patient_id": str})
    assert len(frame) == 2 * len(levels)
    for row in frame.to_dict("records"):
        assert abs(row["value"] - np.mean(truth[(row["patient_id"], row["level"])])) < 1e-12        # contrasts and structures weigh the same
    with pytest.raises(ValueError):                                                             # another structure list is refused
        _run(["score", "--test-set", "m4raw_denoise", "--cache", cache, "--work", work, "--out", out, "--structures", "thalamus"], monkeypatch)


def test_ct_stage_on_synthetic_label_maps(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    nib = pytest.importorskip("nibabel")
    class_map = pytest.importorskip("totalsegmentator.map_to_binary").class_map
    rng = np.random.default_rng(7)
    cache, work, out = tmp_path / "cache", tmp_path / "work", tmp_path / "run"
    levels = ts.TEST_SETS["mayo_ldct_abdomen"]["levels"]
    structures = ts.CT_STRUCTURES["mayo_ldct_abdomen"]
    values_of = {name: index for index, name in class_map["total"].items() if name in structures}
    assert len(values_of) == len(structures)
    record = {"kind": "ct", "test_set": "mayo_ldct_abdomen", "levels": list(levels), "units": ["L1", "L2"], "manifest_sha256": "x"}
    (cache / "mayo_ldct_abdomen").mkdir(parents=True)
    (cache / "mayo_ldct_abdomen" / "cache.json").write_text(json.dumps(record))
    choices = np.array([0, *values_of.values(), 200])
    save = lambda path, array: (path.parent.mkdir(parents=True, exist_ok=True), nib.save(nib.Nifti1Image(array.astype(np.uint8), np.eye(4)), path))
    truth = {}
    for unit in record["units"]:
        reference = rng.choice(choices, (10, 10, 8))
        save(cache / "mayo_ldct_abdomen" / "reference_masks" / f"{unit}.nii.gz", reference)
        for level in levels:
            labels = np.where(rng.random(reference.shape) < 0.08 * ts.level_number(level), rng.choice(choices, reference.shape), reference)
            save(work / "labels" / f"{unit}__{level}.nii.gz", labels)
            truth[(unit, level)] = np.mean([2.0 * ((labels == v) & (reference == v)).sum() / ((labels == v).sum() + (reference == v).sum())
                                            for v in values_of.values()])
    _run(["score", "--test-set", "mayo_ldct_abdomen", "--cache", cache, "--work", work, "--out", out, "--structures", *structures], monkeypatch)
    frame = pd.read_csv(out / "task__mayo_ldct_abdomen.csv", dtype={"patient_id": str})
    assert len(frame) == 2 * len(levels)
    for row in frame.to_dict("records"):
        assert abs(row["value"] - truth[(row["patient_id"], row["level"])]) < 1e-12


# ----------------------------------------------------------------------------- the frozen analysis script


def test_tables_written_by_the_stage_are_accepted_by_the_whole_analysis(tmp_path, monkeypatch):
    """Every task table of a complete synthetic run tree is rewritten by `table_text`; the frozen script analyses
    the tree and gives the task results it gives for its own tables."""
    analysis = _analysis()
    import pandas as pd

    # as in the script's own self-test: its synthetic metric tables do not have the row counts of the real manifests
    for spec in {**analysis.DATASETS, **analysis.EXTERNAL}.values():
        if "rows" in spec:
            monkeypatch.delitem(spec, "rows")

    def tree(name, rewrite):
        root = tmp_path / name
        root.mkdir()
        analysis._synthetic_tree(root, {}, extras=True)
        written = 0
        for path in sorted(root.glob("*/*/seed*/task__*.csv")) if rewrite else ():
            frame = analysis._read_csv(path)
            rows = ts.unit_rows(list(zip(frame["patient_id"], frame["level"], frame["value"])))
            ts.check_rows(rows, sorted(frame["patient_id"].unique()), tuple(frame["level"].unique()))
            path.write_text(ts.table_text(rows))
            written += 1
        result = analysis.analyse(root, tmp_path / f"{name}_tables", None, check_predictions_hash=False)
        return result["tables"]["T3_contrasts"], written

    own, _ = tree("own", False)
    stage, written = tree("stage", True)
    assert written == (1 + 2 + 2 + 3) * 50              # 50 runs per dataset; its own test set and its external ones
    task = lambda table: table[table["measure"].isin(["task_harder", "task_trained"])].reset_index(drop=True)
    assert len(task(stage)) > 0 and len(task(stage)) == len(task(own))
    pd.testing.assert_frame_equal(task(stage), task(own), check_exact=False, rtol=1e-12, atol=1e-12)
