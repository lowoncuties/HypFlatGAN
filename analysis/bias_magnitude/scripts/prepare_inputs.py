#!/usr/bin/env python
"""Build the fixed 8-crop training diagnostic batch per task (clean and Gaussian 75).

Same crops and noise as the reduced-form analysis (run_reduced_form.load_inputs):
the diagnostic batch recorded for the H/E seed-1001 confirmatory run of the task,
re-decoded and hash-verified by the exploratory geometry loader, and Gaussian
sigma = 75/255 from the project's corruption registry with protocol key
"exploratory_geometry_v1", unit key "<source_unit_id>|view<i>", replicate 0.

Run on CPU with the original diagnostic batches and h5py for LoDoPaB-CT.
Writes inputs_<task>.npz (training crops; kept on the server only) and
inputs_<task>.json (records, noise key hashes, array and file SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from bias_magnitude import require_cpu, sha256_file

REPO = Path(__file__).resolve().parents[3]
SHARED = Path(os.environ.get("HYPERGAN_SHARED_ROOT", REPO / "shared"))
REFERENCES = {
    "jsrt_bone": "jsrt_bone_he_m7_generator_confirmatory_fold0_seed1001",
    "lodopab_ct": "lodopab_ct_he_m7_generator_confirmatory_seed1001",
}
PROTOCOL = "exploratory_geometry_v1"


def load_training_batch(task: str, config: Any, run: str) -> dict[str, Any]:
    import pandas as pd
    from hypergan_exp.data.checksums import canonical_pixel_sha256

    batch_path = SHARED / "checkpoint_diagnostics" / run / "artifacts/diagnostic_batch.json"
    batch = json.loads(batch_path.read_text())
    if batch["partition"] != "train" or batch["validation_data_accessed"] or batch[
        "test_data_accessed"
    ]:
        raise ValueError("diagnostic batch is not a training-only batch")
    # Compare recorded locations before mapping them to the local, checksum-verified files.
    manifest = Path(config.data.manifest).resolve()
    if Path(batch["manifest_path"]).resolve() != manifest:
        raise ValueError("diagnostic batch manifest differs from run manifest")
    from hypergan_exp.phase1_config import load_phase1_config

    public = load_phase1_config(REPO / "configs/runs" / f"{run}.yaml")
    manifest = REPO / public.data.manifest
    if sha256_file(manifest) != batch["manifest_sha256"]:
        raise ValueError("training manifest changed since the diagnostic batch")
    frame = pd.read_parquet(manifest)
    root = Path(os.environ.get("HGC_DATA", REPO / "data/raw"))
    root = root / Path(public.data.root).relative_to("data/raw")
    channels = int(config.data.channels)
    crop = int(config.data.crop_size)
    decoded: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def decode(unit: str) -> tuple[np.ndarray, np.ndarray]:
        rows = frame[frame["source_unit_id"].astype(str) == unit]
        if len(rows) != 1:
            raise ValueError(f"unit {unit} is not unique in the manifest")
        row = rows.iloc[0]
        if str(row["partition"]) != "train":
            raise ValueError(f"unit {unit} is not in the training partition")
        if task == "lodopab_ct":
            import h5py
            from hypergan_exp.data.lodopab_real import (
                _derivation_array_sha256,
                _model_view,
            )

            arrays = []
            for kind in ("source", "target"):
                with h5py.File(root / str(row[f"{kind}_relpath"]), "r") as handle:
                    array = np.asarray(
                        handle["data"][int(row[f"{kind}_shard_index"])],
                        dtype=np.float32,
                    )
                if _derivation_array_sha256(array) != str(row[f"{kind}_array_sha256"]):
                    raise ValueError(f"{kind} array hash mismatch for {unit}")
                arrays.append(_model_view(array)[0])
            return arrays[0], arrays[1]
        from hypergan_exp.data.real import _decode_verified

        source = _decode_verified(
            root / str(row["source_relpath"]), channels, str(row["source_sha256"])
        )
        target = _decode_verified(
            root / str(row["target_relpath"]), channels, str(row["target_sha256"])
        )
        return source, target

    sources, targets, records = [], [], []
    for record in sorted(batch["records"], key=lambda item: item["position"]):
        unit = str(record["source_unit_id"])
        if unit not in decoded:
            decoded[unit] = decode(unit)
        source, target = decoded[unit]
        y, x = int(record["crop_y"]), int(record["crop_x"])
        source_crop = np.ascontiguousarray(source[y : y + crop, x : x + crop])
        target_crop = np.ascontiguousarray(target[y : y + crop, x : x + crop])
        if canonical_pixel_sha256(source_crop) != record["source_crop_sha256"]:
            raise ValueError(f"source crop hash mismatch: {unit} view {record['view_index']}")
        if canonical_pixel_sha256(target_crop) != record["target_crop_sha256"]:
            raise ValueError(f"target crop hash mismatch: {unit} view {record['view_index']}")
        sources.append(source_crop)
        targets.append(target_crop)
        records.append(
            {
                key: record[key]
                for key in (
                    "position",
                    "source_unit_id",
                    "view_index",
                    "crop_y",
                    "crop_x",
                    "source_crop_sha256",
                    "target_crop_sha256",
                )
            }
        )
    return {
        "source_u8": np.stack(sources),
        "target_u8": np.stack(targets),
        "records": records,
        "diagnostic_batch_path": str(batch_path),
        "manifest": str(manifest),
        "manifest_sha256": batch["manifest_sha256"],
    }


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", choices=REFERENCES, default=list(REFERENCES))
    args = ap.parse_args()
    require_cpu()
    from hypergan_exp.config import config_hash
    from hypergan_exp.evaluation.corruptions import apply_corruption, paper_corruption_cases
    from hypergan_exp.phase1_config import load_phase1_config

    args.output.mkdir(parents=True, exist_ok=True)
    case = {c.severity: c for c in paper_corruption_cases() if c.corruption == "gaussian"}[75.0]
    for task in args.tasks:
        ref = REFERENCES[task]
        artifacts = SHARED / "training/original_comparison" / ref / "artifacts"
        status = json.loads((artifacts / "run_status.json").read_text())
        config = load_phase1_config(artifacts / "resolved_config.yaml")
        if config_hash(config) != status["config_hash"]:
            raise ValueError(f"config hash mismatch: {ref}")
        batch = load_training_batch(task, config, ref)
        clean = batch["source_u8"].astype(np.float32) / np.float32(255.0)
        noisy, prov = [], []
        for image, record in zip(clean, batch["records"], strict=True):
            key = f"{record['source_unit_id']}|view{record['view_index']}"
            res = apply_corruption(np.ascontiguousarray(image), case, dataset=config.experiment.dataset,
                                   protocol_version=PROTOCOL, source_unit_id=key, replicate=0)
            noisy.append(res.image)
            prov.append({"unit_key": key, "key_sha256": res.key_sha256,
                         "clipping_fraction": res.clipping_fraction})
        gauss = np.stack(noisy).astype(np.float32)
        if clean.ndim == 3:
            clean, gauss = clean[..., None], gauss[..., None]
        path = args.output / f"inputs_{task}.npz"
        np.savez(path, clean=clean, gauss75=gauss)
        info = {"task": task, "reference_run": ref, "dataset": config.experiment.dataset,
                "diagnostic_batch": batch["diagnostic_batch_path"], "manifest_sha256": batch["manifest_sha256"],
                "records": batch["records"], "noise": prov, "noise_case": repr(case), "protocol_key": PROTOCOL,
                "shape": list(clean.shape),
                "array_sha256": {"clean": array_sha256(clean), "gauss75": array_sha256(gauss)},
                "file_sha256": sha256_file(path)}
        (args.output / f"inputs_{task}.json").write_text(json.dumps(info, indent=1, default=str))
        print(task, clean.shape, info["array_sha256"], flush=True)


if __name__ == "__main__":
    main()
