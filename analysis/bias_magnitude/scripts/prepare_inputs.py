#!/usr/bin/env python
"""Build the fixed 8-crop training diagnostic batch per task (clean and Gaussian 75).

Same crops and noise as the reduced-form analysis (run_reduced_form.load_inputs):
the diagnostic batch recorded for the H/E seed-1001 confirmatory run of the task,
re-decoded and hash-verified by the exploratory geometry loader, and Gaussian
sigma = 75/255 from the project's corruption registry with protocol key
"exploratory_geometry_v1", unit key "<source_unit_id>|view<i>", replicate 0.

Run with the post-M4 source tree and the CT environment (h5py for LoDoPaB-CT).
Writes inputs_<task>.npz (training crops; kept on the server only) and
inputs_<task>.json (records, noise key hashes, array and file SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import os
from pathlib import Path

import numpy as np

GEOMETRY_SCRIPTS = Path(os.environ.get("HGC_GEOMETRY_SCRIPTS", "shared/analysis/exploratory_geometry_v1/scripts"))
sys.path.insert(0, str(GEOMETRY_SCRIPTS))
import compute_geometry_features as cgf  # noqa: E402

PROTOCOL = "exploratory_geometry_v1"
REFERENCE_SEED = 1001


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["jsrt_bone", "lodopab_ct"])
    args = ap.parse_args()
    cgf.require_cpu()
    from hypergan_exp.config import config_hash
    from hypergan_exp.evaluation.corruptions import apply_corruption, paper_corruption_cases
    from hypergan_exp.phase1_config import load_phase1_config

    args.output.mkdir(parents=True, exist_ok=True)
    case = {c.severity: c for c in paper_corruption_cases() if c.corruption == "gaussian"}[75.0]
    for task in args.tasks:
        ref = cgf.TASKS[task]["run"].format(arm="he", seed=REFERENCE_SEED)
        artifacts = cgf.TRAINING_ROOT / ref / "artifacts"
        status = json.loads((artifacts / "run_status.json").read_text())
        config = load_phase1_config(artifacts / "resolved_config.yaml")
        if config_hash(config) != status["config_hash"]:
            raise ValueError(f"config hash mismatch: {ref}")
        batch = cgf.load_training_batch(task, config, ref)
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
                "file_sha256": cgf.sha256_file(path)}
        (args.output / f"inputs_{task}.json").write_text(json.dumps(info, indent=1, default=str))
        print(task, clean.shape, info["array_sha256"], flush=True)


if __name__ == "__main__":
    main()
