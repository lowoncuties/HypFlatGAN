"""Stage that writes `task__<test_set>.csv` for a finished run (pilot protocol, sections 5 and 10).

One table per run and test set, with the columns `patient_id`, `level`, `value`: the task-relevant measure of
every test unit at the trained level and at each harder level.

CT (`mayo_ldct_abdomen`, `mayo_ldct_chest`)
    Every slice of the test patients is restored at alpha = 1, 1.5, 2 and 3 (first realization). The inputs are
    computed by the functions that made the manifest files (`ct_scale_residual`, the HU window, `to_uint8`). The
    restored 8-bit slices are mapped back to HU inside the window and segmented with TotalSegmentator (task
    `total`). Value: mean over the listed structures of the Dice against the reference masks. The reference
    masks are those of the full-dose volume in the 8-bit view, mapped back to HU the same way.
MRI (`m4raw_denoise`)
    Every slice of every test volume is restored at the levels x1, x1.25, x1.5, x2 and x3 (the files of the test
    manifest, first realization) and segmented with SynthSeg 1.0. Value: mean over the contrasts of the subject
    and the listed structures (left and right merged) of the Dice against the masks of the reference volume.
Radiographs (`ct2xr_bone`)
    Every test image is restored at every level and realization. Value: mean over the realizations of the bone
    score, with the dataset's own bone component as the bone image.

The work is split so that each part runs where its tools are:

    cache            inputs, references and geometry of a test set, once          (CPU; pydicom, pandas, pyarrow)
    reference-masks  TotalSegmentator on the CT references, once                  (CPU; TotalSegmentator)
    volumes          NIfTI volumes of the MRI references or of restored stacks    (CPU; nibabel)
    restore          the restored stacks of one run                               (GPU; the trainer's environment)
    segment          TotalSegmentator on the restored CT stacks                   (CPU; TotalSegmentator)
    score            the table and the status file                                (CPU)

SynthSeg runs between `volumes` and `score` through its own script. See the data README for setup.
Reference masks are computed once per test set and reused for every run. Nothing but the table and the status
file is written into a run folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .task_measures import bone_score, codes_to_hu, dice, slices_to_ras

CT_STRUCTURES = {
    "mayo_ldct_abdomen": ("liver", "spleen", "kidney_left", "kidney_right", "pancreas", "aorta"),
    "mayo_ldct_chest": ("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                        "lung_middle_lobe_right", "lung_lower_lobe_right", "heart", "aorta", "trachea"),
}
# labels of SynthSeg (FreeSurfer numbering), left and right
MRI_STRUCTURES = {"cerebral_white_matter": (2, 41), "cerebral_cortex": (3, 42), "lateral_ventricle": (4, 43),
                  "thalamus": (10, 49), "caudate": (11, 50), "putamen": (12, 51)}
TEST_SETS = {
    "mayo_ldct_abdomen": {"kind": "ct", "body": "ABDOMEN", "levels": ("alpha_1", "alpha_1.5", "alpha_2", "alpha_3")},
    "mayo_ldct_chest": {"kind": "ct", "body": "CHEST", "levels": ("alpha_1", "alpha_1.5", "alpha_2", "alpha_3")},
    "m4raw_denoise": {"kind": "mri", "levels": ("noise_x1", "noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3")},
    "ct2xr_bone": {"kind": "xr", "levels": ("dose_1", "dose_0.3", "dose_0.1", "dose_0.03", "dose_0.01", "dose_0.003")},
}
# M4Raw headers: field of view 240 mm on 256 pixels, 6 mm between slices; first slice highest, first row in front
M4RAW_PIXEL_MM, M4RAW_SLICE_SPACING_MM = 240.0 / 256.0, 6.0
TABLE_COLUMNS = ("patient_id", "level", "value")
STATUS_NAME = "task_status.json"


# ----------------------------------------------------------------------------- small functions (tested twice)


def level_number(level: str) -> float:
    """The number in a level name: alpha_1.5 -> 1.5, noise_x1.25 -> 1.25, dose_0.003 -> 0.003."""
    prefix, _, text = level.partition("_")
    if prefix not in ("alpha", "noise", "dose") or not text:
        raise ValueError(f"unknown level name: {level}")
    return float(text[1:] if prefix == "noise" else text)


def registry_structures(reason: str) -> tuple[str, ...]:
    """The structure list of a `task:` row of the evaluation registry: the text after "structures:" up to ";"."""
    marker = "structures:"
    if marker not in reason:
        raise ValueError("the registry row names no structures")
    names = tuple(n.strip() for n in reason.split(marker, 1)[1].split(";", 1)[0].split(",") if n.strip())
    if not names or len(set(names)) != len(names):
        raise ValueError("the structure list of the registry row is empty or repeats a name")
    return names


def structure_dice(labels: np.ndarray, reference: np.ndarray, structures: dict) -> dict:
    """Dice of every structure (name -> label values) between two label maps of the same grid."""
    return {name: dice(np.isin(labels, ids), np.isin(reference, ids)) for name, ids in structures.items()}


def mean_dice(values: dict) -> float:
    """Mean over the structures. A structure that is absent from both label maps (NaN) is left out; if every
    structure is absent the value is NaN."""
    finite = [v for v in values.values() if not np.isnan(v)]
    return float(np.mean(finite)) if finite else float("nan")


def unit_rows(values: list[tuple[str, str, float]]) -> list[dict]:
    """(unit, level, value) records -> one row per unit and level: the mean of its records."""
    groups: dict = {}
    for unit, level, value in values:
        groups.setdefault((str(unit), str(level)), []).append(float(value))
    return [{"patient_id": unit, "level": level, "value": float(np.mean(group))}
            for (unit, level), group in sorted(groups.items(), key=lambda item: (item[0][0], level_number(item[0][1])))]


def check_rows(rows: list[dict], units: list[str], levels: tuple[str, ...]) -> None:
    """Every unit at every level exactly once, with a finite value that does not exceed 1."""
    seen = [(r["patient_id"], r["level"]) for r in rows]
    expected = {(str(u), level) for u in units for level in levels}
    if len(seen) != len(set(seen)) or set(seen) != expected:
        raise ValueError("the table does not hold every unit at every level exactly once")
    if any(not np.isfinite(r["value"]) or r["value"] > 1.0 + 1e-12 for r in rows):
        raise ValueError("a value is not finite or exceeds 1")


def table_text(rows: list[dict]) -> str:
    """The table as text: header `patient_id,level,value`, values written so that they are read back exactly."""
    lines = [",".join(TABLE_COLUMNS)]
    for row in rows:
        unit = str(row["patient_id"])
        if "," in unit or '"' in unit or "\n" in unit:
            raise ValueError("a unit name cannot be written without quoting")
        lines.append(f"{unit},{row['level']},{float(row['value'])!r}")
    return "\n".join(lines) + "\n"


def xr_item_order(levels: tuple[str, ...], rows: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Order of the images of one radiograph unit in its stack: by level as listed, then by realization."""
    wanted = [r for r in rows if r[0] in levels]
    if len(set(wanted)) != len(wanted) or {r[0] for r in wanted} != set(levels):
        raise ValueError("a level is missing or a realization is repeated")
    return sorted(wanted, key=lambda r: (levels.index(r[0]), r[1]))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- cache of a test set


def _png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        array = np.array(image)
    if array.dtype != np.uint8 or array.ndim != 2:
        raise ValueError(f"an 8-bit one-channel image is required: {path}")
    return array


def _save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        np.save(stream, array)
    pending.replace(path)


def _manifest(prepared_root: Path, test_set: str):
    import pandas as pd

    path = prepared_root / test_set / "manifests" / f"{test_set}_splitA_test.parquet"
    return pd.read_parquet(path), path


def ct_task_inputs(full_hu: np.ndarray, low_hu: np.ndarray, window: tuple[float, float], levels: tuple[str, ...]) -> dict:
    """8-bit inputs of every slice at the given levels (first realization) and the 8-bit view of the reference."""
    from . import degradations as dg
    from .prep_common import to_uint8, window_to_unit

    view = lambda hu: to_uint8(window_to_unit(hu, *window))
    out = {"reference": view(full_hu)}
    for level in levels:
        alpha = level_number(level)
        out[level] = view(low_hu) if alpha == 1.0 else view(dg.ct_scale_residual(full_hu, low_hu, alpha))
    return out


def cache_ct(test_set: str, prepared_root: Path, raw_root: Path, cache: Path, units: list[str] | None) -> dict:
    from .prepare_mayo import SETTINGS, TEST_SLICE_STRIDE, _series

    spec = TEST_SETS[test_set]
    frame, manifest = _manifest(prepared_root, test_set)
    patients = sorted(frame["patient_id"].unique())
    window = tuple(SETTINGS[spec["body"]]["window"])
    data = prepared_root / test_set / "data"
    for patient in patients:
        if (units and patient not in units) or (cache / "geometry" / f"{patient}.json").exists():
            continue
        folder = raw_root / "mayo_ldct" / spec["body"] / patient
        full, z_full = _series(folder / "Full_Dose_Images")
        low, z_low = _series(folder / "Low_Dose_Images")
        if full.shape != low.shape or not np.allclose(z_full, z_low, atol=1e-3):
            raise ValueError(f"series of {patient} are not aligned")
        geometry = ct_geometry(folder)
        stacks = ct_task_inputs(full, low, window, spec["levels"])
        # the files of the test manifest (every fourth slice) must be these arrays
        compared = different = 0
        for s in range(0, full.shape[0], TEST_SLICE_STRIDE):
            stem = f"{patient}_s{s:04d}"
            pairs = [("reference", f"full/{stem}.png"), ("alpha_1", f"low/{stem}.png")]
            pairs += [(level, f"degraded/{stem}_a{level_number(level):g}_r0.png")
                      for level in spec["levels"] if level != "alpha_1"]
            for name, rel in pairs:
                compared += 1
                different += int(not np.array_equal(_png(data / rel), stacks[name][s]))
        if different:
            raise ValueError(f"{patient}: {different} of {compared} manifest files differ from the computed inputs")
        _save(cache / "reference" / f"{patient}.npy", stacks["reference"])
        for level in spec["levels"]:
            _save(cache / "inputs" / f"{patient}__{level}.npy", stacks[level])
        geometry["manifest_files_compared_and_equal"] = compared
        (cache / "geometry").mkdir(parents=True, exist_ok=True)
        (cache / "geometry" / f"{patient}.json").write_text(json.dumps(geometry, indent=2, sort_keys=True) + "\n")
    return {"units": patients, "manifest_sha256": sha256_file(manifest)}


def ct_geometry(folder: Path) -> dict:
    """Pixel spacing, position of the lowest slice and slice spacing of a patient's full-dose series."""
    import pydicom

    headers = [pydicom.dcmread(p, stop_before_pixels=True) for p in (folder / "Full_Dose_Images").glob("*.dcm")]
    headers.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
    z = np.array([float(ds.ImagePositionPatient[2]) for ds in headers])
    first = headers[0]
    if not np.allclose([float(v) for v in first.ImageOrientationPatient], [1, 0, 0, 0, 1, 0], atol=1e-4):
        raise ValueError(f"{folder.name}: the slices are not axial in the standard orientation")
    spacing = np.diff(z)
    slice_spacing = float(np.median(spacing))            # table positions are rounded: a few steps differ by 0.05 mm
    if np.abs(spacing - slice_spacing).max() > 0.1:
        raise ValueError(f"{folder.name}: uneven slice spacing")
    return {"pixel_spacing": [float(v) for v in first.PixelSpacing],
            "position_first": [float(v) for v in first.ImagePositionPatient], "slice_spacing": slice_spacing,
            "slices": int(len(z))}


def cache_mri(test_set: str, prepared_root: Path, cache: Path, units: list[str] | None) -> dict:
    spec = TEST_SETS[test_set]
    frame, manifest = _manifest(prepared_root, test_set)
    data = prepared_root / test_set / "data"
    subjects = sorted(frame["patient_id"].unique())
    volumes = {}
    for (subject, contrast), group in frame.groupby(["patient_id", "contrast"]):
        volumes.setdefault(subject, []).append(f"{subject}_{contrast}")
        if units and subject not in units:
            continue
        slices = sorted(group["sample_id"].unique())
        reference = group.drop_duplicates("sample_id").sort_values("sample_id")
        if not (cache / "reference" / f"{subject}_{contrast}.npy").exists():
            _save(cache / "reference" / f"{subject}_{contrast}.npy",
                  np.stack([_png(data / rel) for rel in reference["target_relpath"]]))
        for level in spec["levels"]:
            target = cache / "inputs" / f"{subject}_{contrast}__{level}.npy"
            if target.exists():
                continue
            rows = group[(group["level"] == level) & (group["replicate"] == 0)].sort_values("sample_id")
            if rows["sample_id"].tolist() != slices:
                raise ValueError(f"{subject} {contrast} {level}: a slice is missing")
            _save(target, np.stack([_png(data / rel) for rel in rows["source_relpath"]]))
    return {"units": subjects, "volumes": {s: sorted(v) for s, v in volumes.items()}, "manifest_sha256": sha256_file(manifest)}


def cache_xr(test_set: str, prepared_root: Path, raw_root: Path, cache: Path, units: list[str] | None) -> dict:
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    spec = TEST_SETS[test_set]
    frame, manifest = _manifest(prepared_root, test_set)
    data = prepared_root / test_set / "data"
    patients = sorted(frame["patient_id"].unique())
    order = {}
    volume_of = {}
    for patient, group in frame.groupby("patient_id"):
        items = xr_item_order(spec["levels"], list(zip(group["level"], group["replicate"].astype(int))))
        order[patient] = [[level, replicate] for level, replicate in items]
        volume_of[str(group["volume_id"].iloc[0])] = patient
        if (units and patient not in units) or (cache / "inputs" / f"{patient}.npy").exists():
            continue
        rows = group.set_index(["level", "replicate"])
        _save(cache / "reference" / f"{patient}.npy", _png(data / group["target_relpath"].iloc[0]))
        _save(cache / "inputs" / f"{patient}.npy", np.stack([_png(data / rows.loc[(level, replicate), "source_relpath"])
                                                           for level, replicate in items]))
    missing = {v: p for v, p in volume_of.items() if not (cache / "bone" / f"{p}.npy").exists() and (not units or p in units)}
    if missing:                       # the bone component is read from the source files of the dataset
        for file in sorted((raw_root / "ct2xr" / "data").glob("train-*.parquet")):
            table = pq.read_table(file, columns=["volume_name", "bone_translated"]).to_pandas()
            for _, record in table[table["volume_name"].isin(list(missing))].iterrows():
                with Image.open(io.BytesIO(record["bone_translated"]["bytes"])) as image:
                    _save(cache / "bone" / f"{missing.pop(record['volume_name'])}.npy", np.array(image.convert("L"), dtype=np.uint8))
        if missing:
            raise ValueError("a bone component of a test patient was not found")
    return {"units": patients, "order": order, "manifest_sha256": sha256_file(manifest)}


def cache_main(args) -> None:
    kind = TEST_SETS[args.test_set]["kind"]
    cache = args.cache / args.test_set
    if kind == "ct":
        record = cache_ct(args.test_set, args.prepared_root, args.raw_root, cache, args.units)
    elif kind == "mri":
        record = cache_mri(args.test_set, args.prepared_root, cache, args.units)
    else:
        record = cache_xr(args.test_set, args.prepared_root, args.raw_root, cache, args.units)
    record.update(test_set=args.test_set, kind=kind, levels=list(TEST_SETS[args.test_set]["levels"]))
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "cache.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print("cache", args.test_set, len(record["units"]), "units", flush=True)


def _record(cache: Path, test_set: str) -> dict:
    return json.loads((cache / test_set / "cache.json").read_text())


def items_of(record: dict, unit: str) -> list[str]:
    """Names of the input stacks of one unit."""
    if record["kind"] == "ct":
        return [f"{unit}__{level}" for level in record["levels"]]
    if record["kind"] == "mri":
        return [f"{volume}__{level}" for volume in record["volumes"][unit] for level in record["levels"]]
    return [unit]


# ----------------------------------------------------------------------------- restore (GPU, the trainer's code)


def restore_main(args) -> None:
    record = _record(args.cache, args.test_set)
    units = [u for u in record["units"] if not args.units or u in args.units]
    out = args.work / "restored"
    names = [name for unit in units for name in items_of(record, unit)]
    todo = [name for name in names if not (out / f"{name}.npy").exists()]
    if args.identity:
        restore = lambda image: image
    elif todo:
        import torch
        import train.pilot_evaluate as evaluator
        from train.config import load_config

        if hasattr(evaluator, "set_determinism"):          # the settings under which the evaluator restores
            evaluator.set_determinism()
        restore = evaluator.restorer(load_config(str(args.config)), args.run, torch.device(args.device))
    started, images = time.perf_counter(), 0
    for name in todo:
        stack = np.load(args.cache / args.test_set / "inputs" / f"{name}.npy")
        restored = np.stack([restore(image) for image in stack])
        if restored.dtype != np.uint8 or restored.shape != stack.shape:
            raise ValueError(f"{name}: the restored stack is not 8-bit or changed its shape")
        _save(out / f"{name}.npy", restored)
        images += len(stack)
    seconds = time.perf_counter() - started
    (args.work / "restore.json").write_text(json.dumps(
        {"stacks": len(names), "restored_now": len(todo), "images_now": images, "seconds_now": seconds,
         "identity": bool(args.identity)}, indent=2, sort_keys=True) + "\n")
    print("restored", len(todo), "stacks,", images, "images,", round(seconds, 1), "s", flush=True)


# ----------------------------------------------------------------------------- CT: segmentation


def _hu_image(codes: np.ndarray, geometry: dict, window: tuple[float, float]):
    import nibabel as nib

    array, affine = slices_to_ras(codes_to_hu(codes, *window).astype(np.float32), geometry["pixel_spacing"],
                                  geometry["position_first"], geometry["slice_spacing"])
    return nib.Nifti1Image(array, affine)


def _totalsegmentator(image, structures: tuple[str, ...], threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Label map of the listed structures (label values of the task `total`) on the grid of the image, and its affine."""
    import torch
    from totalsegmentator.python_api import totalsegmentator

    torch.set_num_threads(threads)
    result = totalsegmentator(image, None, ml=True, task="total", roi_subset=list(structures), fast=False,
                              device="cpu", quiet=True, nr_thr_resamp=threads, nr_thr_saving=1)
    return np.asarray(result.dataobj).astype(np.uint8), result.affine


def _ct_segment(names: list[tuple[str, str]], source: Path, target: Path, cache: Path, test_set: str,
                structures: tuple[str, ...], threads: int) -> None:
    """Segment the stacks `source/<name>.npy` of the given (name, patient) pairs into `target/<name>.nii.gz`."""
    import nibabel as nib
    from .prepare_mayo import SETTINGS

    window = tuple(SETTINGS[TEST_SETS[test_set]["body"]]["window"])
    target.mkdir(parents=True, exist_ok=True)
    for name, patient in names:
        final = target / f"{name}.nii.gz"
        claim = target / f"{name}.claim"
        if final.exists():
            continue
        try:                                   # several processes may share the list: one claim per volume
            claim.open("x").close()
        except FileExistsError:
            continue
        geometry = json.loads((cache / test_set / "geometry" / f"{patient}.json").read_text())
        started = time.perf_counter()
        labels, affine = _totalsegmentator(_hu_image(np.load(source / f"{name}.npy"), geometry, window), structures, threads)
        pending = target / f"{name}.pending.nii.gz"
        nib.save(nib.Nifti1Image(labels, affine), pending)
        pending.replace(final)
        claim.unlink()
        print("segmented", name, round(time.perf_counter() - started), "s", flush=True)


def reference_masks_main(args) -> None:
    record = _record(args.cache, args.test_set)
    if record["kind"] != "ct":
        raise ValueError("reference masks of this kind are made by `volumes` and the SynthSeg script")
    units = [u for u in record["units"] if not args.units or u in args.units]
    _ct_segment([(u, u) for u in units], args.cache / args.test_set / "reference",
                args.cache / args.test_set / "reference_masks", args.cache, args.test_set, tuple(args.structures), args.threads)


def segment_main(args) -> None:
    record = _record(args.cache, args.test_set)
    units = [u for u in record["units"] if not args.units or u in args.units]
    _ct_segment([(name, unit) for unit in units for name in items_of(record, unit)], args.work / "restored",
                args.work / "labels", args.cache, args.test_set, tuple(args.structures), args.threads)


# ----------------------------------------------------------------------------- MRI: volumes for SynthSeg


def volumes_main(args) -> None:
    """NIfTI volumes of the reference stacks (into the cache) or of the restored stacks (into the work folder)."""
    import nibabel as nib

    record = _record(args.cache, args.test_set)
    if record["kind"] != "mri":
        raise ValueError("volumes are written for the MRI test set only")
    units = [u for u in record["units"] if not args.units or u in args.units]
    if args.what == "reference":
        source, target = args.cache / args.test_set / "reference", args.cache / args.test_set / "reference_volumes"
        names = [volume for unit in units for volume in record["volumes"][unit]]
    else:
        source, target = args.work / "restored", args.work / "volumes"
        names = [name for unit in units for name in items_of(record, unit)]
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        final = target / f"{name}.nii.gz"
        if final.exists():
            continue
        stack = np.load(source / f"{name}.npy")[::-1]                 # lowest slice first
        array, affine = slices_to_ras(stack.astype(np.float32), (M4RAW_PIXEL_MM, M4RAW_PIXEL_MM),
                                      (-120.0, -120.0, 0.0), M4RAW_SLICE_SPACING_MM)
        pending = target / f"{name}.pending.nii.gz"
        nib.save(nib.Nifti1Image(array, affine), pending)
        pending.replace(final)
    print("volumes", args.what, len(names), flush=True)


# ----------------------------------------------------------------------------- score: the table and the status


def ct_values(record: dict, cache: Path, work: Path, test_set: str, structures: tuple[str, ...], units: list[str]):
    import nibabel as nib
    from totalsegmentator.map_to_binary import class_map

    label_of = {name: index for index, name in class_map["total"].items()}
    ids = {name: (label_of[name],) for name in structures}
    load = lambda path: np.asarray(nib.load(path).dataobj).astype(np.uint8)
    values, detail = [], {}
    for unit in units:
        reference = load(cache / test_set / "reference_masks" / f"{unit}.nii.gz")
        for level in record["levels"]:
            per_structure = structure_dice(load(work / "labels" / f"{unit}__{level}.nii.gz"), reference, ids)
            values.append((unit, level, mean_dice(per_structure)))
            detail[f"{unit}__{level}"] = per_structure
    return values, detail


def mri_values(record: dict, cache: Path, work: Path, test_set: str, structures: tuple[str, ...], units: list[str]):
    import nibabel as nib

    ids = {name: MRI_STRUCTURES[name] for name in structures}
    load = lambda path: np.asarray(nib.load(path).dataobj).astype(np.int32)
    values, detail = [], {}
    for unit in units:
        for volume in record["volumes"][unit]:
            reference = load(cache / test_set / "reference_masks" / f"{volume}_synthseg.nii.gz")
            for level in record["levels"]:
                per_structure = structure_dice(load(work / "labels" / f"{volume}__{level}_synthseg.nii.gz"), reference, ids)
                for value in per_structure.values():           # every structure of every contrast weighs the same
                    if not np.isnan(value):                    # absent from both label maps: left out, as for CT
                        values.append((unit, level, value))
                detail[f"{volume}__{level}"] = per_structure
    return values, detail


def xr_values(record: dict, cache: Path, work: Path, test_set: str, units: list[str]):
    values, detail = [], {}
    for unit in units:
        reference = np.load(cache / test_set / "reference" / f"{unit}.npy").astype(np.float64)
        bone = np.load(cache / test_set / "bone" / f"{unit}.npy").astype(np.float64)
        restored = np.load(work / "restored" / f"{unit}.npy")
        for image, (level, replicate) in zip(restored, record["order"][unit]):
            value = bone_score(image.astype(np.float64), reference, bone)
            values.append((unit, level, value))
            detail[f"{unit}__{level}__r{replicate}"] = value
    return values, detail


def score_main(args) -> None:
    record = _record(args.cache, args.test_set)
    units = [u for u in record["units"] if not args.units or u in args.units]
    structures = tuple(args.structures or ())
    if record["kind"] == "ct":
        if set(structures) != set(CT_STRUCTURES[args.test_set]) and not args.allow_other_structures:
            raise ValueError("the structure list differs from the list of the feasibility check")
        values, detail = ct_values(record, args.cache, args.work, args.test_set, structures, units)
    elif record["kind"] == "mri":
        if set(structures) != set(MRI_STRUCTURES) and not args.allow_other_structures:
            raise ValueError("the structure list differs from the list of the feasibility check")
        values, detail = mri_values(record, args.cache, args.work, args.test_set, structures, units)
    else:
        values, detail = xr_values(record, args.cache, args.work, args.test_set, units)
    rows = unit_rows(values)
    check_rows(rows, units, tuple(record["levels"]))
    (args.work / "detail.json").write_text(json.dumps(detail, indent=2, sort_keys=True) + "\n")
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / f"task__{args.test_set}.csv"
    pending = table.with_name(table.name + ".pending")
    pending.write_text(table_text(rows))
    pending.replace(table)
    status = {"status": "COMPLETED", "test_set": args.test_set, "table": table.name, "sha256": sha256_file(table),
              "rows": len(rows), "units": len(units), "levels": list(record["levels"]), "structures": list(structures),
              "units_limited_to": args.units or None, "stage": args.stage_version, "tool": args.tool,
              "test_manifest_sha256": record["manifest_sha256"],
              "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (args.out / STATUS_NAME).write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print("table", table, len(rows), "rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, function, *, work=False, structures=False):
        sub = commands.add_parser(name)
        sub.add_argument("--test-set", required=True, choices=sorted(TEST_SETS))
        sub.add_argument("--cache", required=True, type=Path)
        sub.add_argument("--units", nargs="*", default=None, help="limit to these units (checks and demonstrations)")
        if work:
            sub.add_argument("--work", required=True, type=Path)
        if structures:
            sub.add_argument("--structures", nargs="*", default=None)
            sub.add_argument("--threads", type=int, default=8)
        sub.set_defaults(function=function)
        return sub

    cache = add("cache", cache_main)
    cache.add_argument("--prepared-root", required=True, type=Path)
    cache.add_argument("--raw-root", required=True, type=Path)
    add("reference-masks", reference_masks_main, structures=True)
    volumes = add("volumes", volumes_main)
    volumes.add_argument("--what", required=True, choices=("reference", "restored"))
    volumes.add_argument("--work", type=Path, default=None)
    restore = add("restore", restore_main, work=True)
    restore.add_argument("--config", type=Path, default=None)
    restore.add_argument("--run", type=Path, default=None)
    restore.add_argument("--device", default="cuda")
    restore.add_argument("--identity", action="store_true", help="copy the inputs (check against the feasibility values)")
    add("segment", segment_main, work=True, structures=True)
    score = add("score", score_main, work=True, structures=True)
    score.add_argument("--out", required=True, type=Path, help="the run folder (table and status file)")
    score.add_argument("--stage-version", default="")
    score.add_argument("--tool", default="")
    score.add_argument("--allow-other-structures", action="store_true")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
