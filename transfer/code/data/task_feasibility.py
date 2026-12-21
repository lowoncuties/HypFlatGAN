"""Feasibility check of the task-relevant measures (protocol, section 5), on reference and input images only.

No network output is used. Three commands, one per modality; each writes JSON records that the feasibility
report in `pilot/` is written from. CPU only.

    python -m data.task_feasibility ct --body ABDOMEN --raw <mayo_ldct> --prepared <mayo_ldct_abdomen> --out <dir>
    python -m data.task_feasibility radiographs --prepared-root <data/prepared> --ct2xr-raw <ct2xr> --out <file>
    python -m data.task_feasibility mri-volumes --prepared <m4raw_denoise> --out <dir>
    python -m data.task_feasibility mri-score --out <dir>

CT. For every test patient of split A, four volumes are segmented with TotalSegmentator (task `total`):
the full-dose volume in HU as stored in the DICOM files (`reference_hu`); the same volume in the 8-bit view of
the networks, mapped back to HU inside the window (`reference_view`); and the inputs at the trained level
(alpha = 1) and at the hardest level (alpha = 3), computed for every slice by the functions that made the
manifest files and mapped back to HU the same way. The Dice of every listed structure is taken against the masks
of `reference_hu` and against the masks of `reference_view`.

MRI. `mri-volumes` writes, for every test subject and contrast of M4Raw (split A), the reference volume and the
inputs at the trained level (one repetition) and at the hardest level (noise x3, first realization) as NIfTI
files built from the prepared 8-bit files. SynthSeg is then run on the three folders by its own script, in its own
environment. `mri-score` reads the label maps and takes the Dice of every listed structure (both sides merged)
against the masks of the reference volume.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import degradations as dg
from .prep_common import to_uint8, window_to_unit
from .task_measures import bone_coefficient, codes_to_hu, dice, slices_to_ras

CT_STRUCTURES = {
    "ABDOMEN": ["liver", "spleen", "kidney_left", "kidney_right", "pancreas", "aorta"],
    "CHEST": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right",
              "lung_lower_lobe_right", "heart", "aorta", "trachea"],
}
CT_VIEWS = ("reference_hu", "reference_view", "input_alpha_1", "input_alpha_3")
HARDEST_ALPHA = 3.0


# ----------------------------------------------------------------------------- CT


def _read_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.array(image)


def ct_volumes(body: str, folder: Path, prepared: Path | None, patient: str) -> tuple[dict, dict, dict]:
    """The four HU volumes of one patient, the geometry of the series, and the comparison with the prepared files."""
    import pydicom

    from .prepare_mayo import SETTINGS, TEST_SLICE_STRIDE, _series

    low_w, high_w = SETTINGS[body]["window"]
    full, z = _series(folder / "Full_Dose_Images")
    low, z_low = _series(folder / "Low_Dose_Images")
    if full.shape != low.shape or not np.allclose(z, z_low, atol=1e-3):
        raise ValueError(f"series of {patient} are not aligned")
    first = min((pydicom.dcmread(p, stop_before_pixels=True) for p in (folder / "Full_Dose_Images").glob("*.dcm")),
                key=lambda ds: float(ds.ImagePositionPatient[2]))
    orientation = [float(v) for v in first.ImageOrientationPatient]
    if not np.allclose(orientation, [1, 0, 0, 0, 1, 0], atol=1e-4):
        raise ValueError(f"{patient}: the slices are not axial in the standard orientation: {orientation}")
    spacing = np.diff(z)
    slice_spacing = float(np.median(spacing))            # table positions are rounded: a few steps differ by 0.05 mm
    if np.abs(spacing - slice_spacing).max() > 0.1:
        raise ValueError(f"{patient}: uneven slice spacing")
    geometry = {"pixel_spacing": [float(v) for v in first.PixelSpacing],
                "position_first": [float(v) for v in first.ImagePositionPatient], "slice_spacing": slice_spacing,
                "slice_spacing_min_max": [float(spacing.min()), float(spacing.max())],
                "slices": int(full.shape[0]), "slice_thickness": float(first.SliceThickness)}
    view = lambda hu: to_uint8(window_to_unit(hu, low_w, high_w))
    codes = {"reference_view": view(full), "input_alpha_1": view(low),
             "input_alpha_3": view(dg.ct_scale_residual(full, low, HARDEST_ALPHA))}
    files = {"compared_slices": 0, "different_files": 0}
    if prepared is not None:            # the files of the test manifest (every fourth slice) must be these arrays
        for s in range(0, full.shape[0], TEST_SLICE_STRIDE):
            stem = f"{patient}_s{s:04d}"
            for name, rel in (("reference_view", f"full/{stem}.png"), ("input_alpha_1", f"low/{stem}.png"),
                              ("input_alpha_3", f"degraded/{stem}_a3_r0.png")):
                files["different_files"] += int(not np.array_equal(_read_png(prepared / "data" / rel), codes[name][s]))
            files["compared_slices"] += 1
    volumes = {"reference_hu": full, **{k: codes_to_hu(v, low_w, high_w) for k, v in codes.items()}}
    return volumes, geometry, files


def ct_patient(body: str, patient: str, raw: Path, prepared: Path, out: Path, threads: int, fast: bool) -> dict:
    import nibabel as nib
    import torch
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    torch.set_num_threads(threads)
    structures = CT_STRUCTURES[body]
    label_of = {name: index for index, name in class_map["total"].items()}
    volumes, geometry, files = ct_volumes(body, raw / body / patient, prepared, patient)
    masks, seconds = {}, {}
    for name in CT_VIEWS:
        array, affine = slices_to_ras(volumes[name].astype(np.float32), geometry["pixel_spacing"],
                                      geometry["position_first"], geometry["slice_spacing"])
        started = time.time()
        result = totalsegmentator(nib.Nifti1Image(array, affine), None, ml=True, task="total", roi_subset=structures,
                                  fast=fast, device="cpu", quiet=True, nr_thr_resamp=threads, nr_thr_saving=1)
        seconds[name] = time.time() - started
        labels = np.asarray(result.dataobj).astype(np.uint8)
        (out / "masks").mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(labels, result.affine), out / "masks" / f"{patient}_{name}.nii.gz")
        masks[name] = {s: labels == label_of[s] for s in structures}
    voxel_ml = float(np.prod(geometry["pixel_spacing"]) * geometry["slice_spacing"]) / 1000.0
    record = {"patient": patient, "body": body, "geometry": geometry, "prepared_files": files, "fast": fast,
              "seconds": seconds, "threads": threads,
              "volume_ml": {name: {s: float(masks[name][s].sum() * voxel_ml) for s in structures} for name in CT_VIEWS},
              "dice_against_reference_hu": {name: {s: dice(masks[name][s], masks["reference_hu"][s]) for s in structures}
                                            for name in CT_VIEWS[1:]},
              "dice_against_reference_view": {name: {s: dice(masks[name][s], masks["reference_view"][s])
                                                     for s in structures} for name in CT_VIEWS[2:]}}
    return record


def ct_main(args) -> None:
    from importlib.metadata import version

    import pandas as pd
    import torch

    from .prepare_mayo import SETTINGS

    dataset = SETTINGS[args.body]["dataset"]
    manifest = pd.read_parquet(args.prepared / "manifests" / f"{dataset}_splitA_test.parquet")
    patients = sorted(manifest["patient_id"].unique())
    if args.patients:
        patients = [p for p in patients if p in args.patients]
    args.out.mkdir(parents=True, exist_ok=True)
    for patient in patients:
        target = args.out / f"{patient}{'_fast' if args.fast else ''}.json"
        if target.exists():
            continue
        try:                                # several processes may share the list: one claim per patient
            target.with_suffix(".claim").open("x").close()
        except FileExistsError:
            continue
        record = ct_patient(args.body, patient, args.raw, args.prepared, args.out, args.threads, args.fast)
        record["versions"] = {"totalsegmentator": version("TotalSegmentator"), "nnunetv2": version("nnunetv2"),
                              "torch": torch.__version__, "numpy": np.__version__}
        target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print("done", patient, {k: round(v) for k, v in record["seconds"].items()}, flush=True)


# ----------------------------------------------------------------------------- MRI

# labels of SynthSeg (FreeSurfer numbering), left and right
MRI_STRUCTURES = {"cerebral_white_matter": (2, 41), "cerebral_cortex": (3, 42), "lateral_ventricle": (4, 43),
                  "thalamus": (10, 49), "caudate": (11, 50), "putamen": (12, 51)}
MRI_VIEWS = {"reference": None, "input_x1": ("noise_x1", 0), "input_x3": ("noise_x3", 0)}
# M4Raw headers: field of view 240 mm on 256 pixels, spacing between slices 6 mm (thickness 5 mm), transverse,
# head first supine. In the prepared files the first slice is the highest and the first row the front of the head.
M4RAW_PIXEL_MM, M4RAW_SLICE_SPACING_MM = 240.0 / 256.0, 6.0


def mri_volumes_main(args) -> None:
    import nibabel as nib
    import pandas as pd

    manifest = pd.read_parquet(args.prepared / "manifests" / "m4raw_denoise_splitA_test.parquet")
    written = 0
    for (subject, contrast), group in manifest.groupby(["patient_id", "contrast"]):
        for view, level in MRI_VIEWS.items():
            if level is None:
                rows = group.drop_duplicates("sample_id").sort_values("sample_id")
                paths = rows["target_relpath"].tolist()
            else:
                rows = group[(group["level"] == level[0]) & (group["replicate"] == level[1])].sort_values("sample_id")
                paths = rows["source_relpath"].tolist()
            if len(paths) != group["sample_id"].nunique():
                raise ValueError(f"{subject} {contrast} {view}: a slice is missing")
            volume = np.stack([_read_png(args.prepared / "data" / rel) for rel in paths])[::-1]   # lowest slice first
            array, affine = slices_to_ras(volume.astype(np.float32), (M4RAW_PIXEL_MM, M4RAW_PIXEL_MM),
                                          (-120.0, -120.0, 0.0), M4RAW_SLICE_SPACING_MM)
            (args.out / "volumes" / view).mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(array, affine), args.out / "volumes" / view / f"{subject}_{contrast}.nii.gz")
            written += 1
    print("volumes written:", written)


def mri_score_main(args) -> None:
    import nibabel as nib

    records = []
    for path in sorted((args.out / "segmentations" / "reference").glob("*_synthseg.nii.gz")):
        subject, contrast = path.name.replace("_synthseg.nii.gz", "").rsplit("_", 1)
        labels = {view: np.asarray(nib.load(args.out / "segmentations" / view / path.name).dataobj).astype(np.int32)
                  for view in MRI_VIEWS}
        voxel_ml = float(np.prod(nib.load(path).header.get_zooms()[:3])) / 1000.0
        masks = {view: {s: np.isin(labels[view], ids) for s, ids in MRI_STRUCTURES.items()} for view in MRI_VIEWS}
        records.append({"subject": subject, "contrast": contrast,
                        "volume_ml": {s: float(masks["reference"][s].sum() * voxel_ml) for s in MRI_STRUCTURES},
                        "labels_in_reference": int(len(np.unique(labels["reference"])) - 1),
                        "dice": {view: {s: dice(masks[view][s], masks["reference"][s]) for s in MRI_STRUCTURES}
                                 for view in ("input_x1", "input_x3")}})
    # agreement of the reference segmentations of two contrasts of the same subject (same slices, same session)
    by_subject: dict = {}
    for path in sorted((args.out / "segmentations" / "reference").glob("*_synthseg.nii.gz")):
        subject, contrast = path.name.replace("_synthseg.nii.gz", "").rsplit("_", 1)
        by_subject.setdefault(subject, {})[contrast] = np.asarray(nib.load(path).dataobj).astype(np.int32)
    between = []
    for subject, maps in by_subject.items():
        if {"T1", "T2"} <= set(maps) and maps["T1"].shape == maps["T2"].shape:
            between.append({"subject": subject, **{s: dice(np.isin(maps["T1"], ids), np.isin(maps["T2"], ids))
                                                   for s, ids in MRI_STRUCTURES.items()}})
    (args.out / "mri_records.json").write_text(json.dumps(
        {"structures": {k: list(v) for k, v in MRI_STRUCTURES.items()}, "volumes": records,
         "reference_T1_against_reference_T2": between}, indent=2, sort_keys=True) + "\n")
    print("volumes scored:", len(records), "subjects with T1 and T2:", len(between))


# ----------------------------------------------------------------------------- radiographs


def _levels_of(frame, unit: str) -> dict:
    """level -> list of source paths (realizations) of one unit of a radiograph test manifest."""
    rows = frame[frame["patient_id"] == unit]
    return {level: group.sort_values("replicate")["source_relpath"].tolist() for level, group in rows.groupby("level")}


def radiograph_set(name: str, manifest: Path, root: Path, bone_of_unit=None, limit: int | None = None) -> dict:
    """The measure for the identity map (output = input) at every level, and for three synthetic outputs.

    The bone image is clean radiograph minus reference, or what `bone_of_unit` returns (ct2xr: the dataset's own
    bone component). Synthetic outputs at the hardest level: the reference itself (score 1 expected), the
    reference plus half the bone image (0.5 expected), and the reference plus the noise of the hardest input
    without any bone (to see what noise alone does to the score).
    """
    import pandas as pd

    from .torch_datasets import load_gray_uint8

    frame = pd.read_parquet(manifest)
    units = sorted(frame["patient_id"].unique())[:limit]
    levels = sorted(frame["level"].unique(), key=lambda v: -float(v.split("_")[1]))
    hardest = levels[-1]
    per_level = {level: [] for level in levels}
    coefficient = {level: [] for level in levels}
    synthetic = {"reference": [], "reference_plus_half_bone": [], "reference_plus_noise_of_hardest_input": []}
    own_bone = {"coefficient_of_radiograph_minus_reference_on_bone": [], "correlation": []}
    for unit in units:
        rows = frame[frame["patient_id"] == unit]
        reference = load_gray_uint8(root / rows["target_relpath"].iloc[0]).astype(np.float64)
        paths = _levels_of(frame, unit)
        clean = load_gray_uint8(root / paths["dose_1"][0]).astype(np.float64)
        bone = clean - reference if bone_of_unit is None else bone_of_unit(rows.iloc[0]).astype(np.float64)
        if bone_of_unit is not None:
            own_bone["coefficient_of_radiograph_minus_reference_on_bone"].append(bone_coefficient(clean, reference, bone))
            own_bone["correlation"].append(float(np.corrcoef((clean - reference).ravel(), bone.ravel())[0, 1]))
        for level in levels:
            values = [bone_coefficient(load_gray_uint8(root / rel).astype(np.float64), reference, bone)
                      for rel in paths[level]]
            coefficient[level].append(float(np.mean(values)))
            per_level[level].append(float(np.mean([1.0 - abs(v) for v in values])))
        noise = load_gray_uint8(root / paths[hardest][0]).astype(np.float64) - clean
        synthetic["reference"].append(1.0 - abs(bone_coefficient(reference, reference, bone)))
        synthetic["reference_plus_half_bone"].append(1.0 - abs(bone_coefficient(reference + 0.5 * bone, reference, bone)))
        synthetic["reference_plus_noise_of_hardest_input"].append(
            1.0 - abs(bone_coefficient(reference + noise, reference, bone)))
    summary = lambda values: {"mean": float(np.mean(values)), "sd": float(np.std(values)),
                              "min": float(np.min(values)), "max": float(np.max(values))}
    trained, hard = np.array(per_level["dose_1"]), np.array(per_level[hardest])
    return {"set": name, "units": len(units), "levels": levels, "hardest_level": hardest,
            "bone_image": "clean radiograph minus reference" if bone_of_unit is None else "the dataset's bone component",
            "score_of_the_input": {level: summary(per_level[level]) for level in levels},
            "bone_coefficient_of_the_input": {level: summary(coefficient[level]) for level in levels},
            "units_where_hardest_scores_lower_than_trained": int(np.sum(hard < trained)),
            "mean_score_hardest_minus_trained": float(np.mean(hard - trained)),
            "synthetic_outputs_at_the_hardest_level": {k: summary(v) for k, v in synthetic.items()},
            **({"own_bone_component": {k: summary(v) for k, v in own_bone.items()}} if bone_of_unit else {})}


def radiographs_main(args) -> None:
    import io

    import pandas as pd
    import pyarrow.parquet as pq
    from PIL import Image

    root = args.prepared_root
    results = []
    for name in ("jsrt_bone_anchor", "szch_des"):
        results.append(radiograph_set(name, root / name / "manifests" / f"{name}_test.parquet", root / name / "data"))
    # ct2xr: the bone component of the test patients is read from the source files (it is not a prepared file)
    manifest = root / "ct2xr_bone" / "manifests" / "ct2xr_bone_splitA_test.parquet"
    wanted = set(pd.read_parquet(manifest)["volume_id"])
    bones = {}
    for file in sorted((args.ct2xr_raw / "data").glob("train-*.parquet")):
        table = pq.read_table(file, columns=["volume_name", "bone_translated"]).to_pandas()
        for _, record in table[table["volume_name"].isin(wanted)].iterrows():
            with Image.open(io.BytesIO(record["bone_translated"]["bytes"])) as image:
                bones[record["volume_name"]] = np.array(image.convert("L"), dtype=np.uint8)
    if set(bones) != wanted:
        raise ValueError("a bone component of a ct2xr test patient was not found")
    results.append(radiograph_set("ct2xr_bone", manifest, root / "ct2xr_bone" / "data",
                                  bone_of_unit=lambda row: bones[row["volume_id"]]))
    results.append(radiograph_set("ct2xr_bone", manifest, root / "ct2xr_bone" / "data"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"measure": "1 - |least-squares coefficient of (output - reference) on the bone "
                                               "image|, both with their image means removed",
                                    "sets": results}, indent=2, sort_keys=True) + "\n")
    for result in results:
        print(result["set"], result["bone_image"], {k: round(v["mean"], 4) for k, v in result["score_of_the_input"].items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    ct = commands.add_parser("ct")
    ct.add_argument("--body", required=True, choices=sorted(CT_STRUCTURES))
    ct.add_argument("--raw", required=True, type=Path)
    ct.add_argument("--prepared", required=True, type=Path)
    ct.add_argument("--out", required=True, type=Path)
    ct.add_argument("--threads", type=int, default=8)
    ct.add_argument("--patients", nargs="*", default=None)
    ct.add_argument("--fast", action="store_true", help="the 3 mm model of the tool instead of the 1.5 mm model")
    radiographs = commands.add_parser("radiographs")
    radiographs.add_argument("--prepared-root", required=True, type=Path)
    radiographs.add_argument("--ct2xr-raw", required=True, type=Path)
    radiographs.add_argument("--out", required=True, type=Path)
    volumes = commands.add_parser("mri-volumes")
    volumes.add_argument("--prepared", required=True, type=Path)
    volumes.add_argument("--out", required=True, type=Path)
    score = commands.add_parser("mri-score")
    score.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    {"ct": ct_main, "radiographs": radiographs_main, "mri-volumes": mri_volumes_main,
     "mri-score": mri_score_main}[args.command](args)


if __name__ == "__main__":
    main()
