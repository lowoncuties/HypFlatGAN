"""Shared definitions for the post hoc mechanism analysis (see ../README.md). CPU only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HG = Path(os.environ.get("HYPERGAN_SHARED_ROOT", "shared"))
EVAL0 = HG / "post-m4-generator-confirmatory-v2/evaluation"
FLAT = HG / "followup_r1/flat_v1"
SUBSET_SEED = 20261113
SIGMA_ORDER = {0: 0, 15: 3, 35: 5, 75: 7}  # 8-bit sigma -> evaluator severity_order (Gaussian axis)
TASKS = ("jsrt_bone", "lodopab_ct_exploratory")


def run_dir(task: str, arm: str, seed: int) -> Path:
    if task == "jsrt_bone":
        if arm in ("ee", "he"):
            return EVAL0 / f"jsrt_bone_{arm}_m7_generator_confirmatory_fold0_seed{seed}"
        tag = {"c0": "r0", "c1": "r1reduced"}[arm]
        return FLAT / "evaluation" / f"jsrt_bone_he_followup_r1c_{tag}_fold0_seed{seed}"
    if arm in ("ee", "he"):
        return EVAL0 / f"lodopab_ct_{arm}_m7_generator_confirmatory_seed{seed}"
    tag = {"c0": "r0", "c1": "r1reduced"}[arm]
    return FLAT / "evaluation" / f"lodopab_ct_exploratory_he_followup_r1c_{tag}_seed{seed}"


def config_path(task: str, arm: str, seed: int) -> Path:
    tree = "code_a3" if task == "jsrt_bone" else "code_a2"
    return FLAT / tree / "train/configs/experiment/followup_r1c" / f"{run_dir(task, arm, seed).name}.yaml"


SEEDS = {
    "jsrt_bone": {"ee": (1001, 1002, 1003), "he": (1001, 1002, 1003), "c0": (1001, 1002, 1003),
                  "c1": (1001, 1002, 1003)},
    "lodopab_ct_exploratory": {"ee": (1001, 1002, 1003), "he": (1001, 1002, 1003),
                               "c0": (1001, 1002, 1003, 1004, 1005), "c1": (1004, 1006, 1007, 1008, 1009)},
}


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a); h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def gaussian_manifest(task: str, arm: str, seed: int) -> pd.DataFrame:
    pm = pd.read_parquet(run_dir(task, arm, seed) / "artifacts/prediction_manifest.parquet")
    return pm[(pm.corruption_axis == "gaussian") & (pm.replicate == 0)
              & pm.severity_order.isin(list(SIGMA_ORDER.values()))].copy()


def select_subset(task: str) -> list[str]:
    """Fixed, seeded 10-image subset (rule in README). Uses one run's manifest (all runs share the test set)."""
    pm = gaussian_manifest(task, "he", 1001)
    rng = np.random.default_rng(SUBSET_SEED)
    base = pm[pm.severity_order == 0]
    if task == "jsrt_bone":
        ids = sorted(base.source_unit_id.astype(str))
        return sorted(rng.choice(ids, size=10, replace=False).tolist())
    # LoDoPaB-CT: the evaluator-side fixed sample of failure_modes_extract.py (5 evenly spaced slices per
    # patient), then 10 distinct patients and one of their 5 sampled slices.
    sample = {}
    for pat, g in base.groupby("independent_unit_id"):
        ids = sorted(g.source_unit_id.astype(str))
        idx = np.unique(np.linspace(0, len(ids) - 1, 5).round().astype(int))
        sample[str(pat)] = [ids[i] for i in idx]
    patients = sorted(sample)
    chosen = rng.choice(patients, size=10, replace=False).tolist()
    return sorted(str(rng.choice(sample[p])) for p in chosen)


def load_test_images(task: str, ids: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Clean source and target (uint8, HxWx1) for the given ids, decoded with sha checks."""
    settings = json.loads((run_dir(task, "he", 1001) / "artifacts/evaluation_settings.json").read_text())
    root, manifest = Path(settings["data_root"]), Path(settings["manifest_path"])
    out = {}
    if task == "lodopab_ct_exploratory":
        from hypergan_exp.data.lodopab_real import MemoryCachedLodopabDataset
        ds = MemoryCachedLodopabDataset(root=root, manifest=manifest, partition="test", decode_workers=8,
                                        allow_locked_test=True)
        pos = {s: i for i, s in enumerate(ds.source_ids)}
        for sid in ids:
            out[sid] = (np.asarray(ds.sources[pos[sid]]), np.asarray(ds.targets[pos[sid]]))
        return out
    from hypergan_exp.data.real import _decode_verified
    man = pd.read_parquet(manifest).set_index("source_unit_id", drop=False)
    for sid in ids:
        r = man.loc[sid]
        out[sid] = (_decode_verified(root / str(r["source_relpath"]), 1, str(r["source_sha256"])),
                    _decode_verified(root / str(r["target_relpath"]), 1, str(r["target_sha256"])))
    return out


def corrupted_inputs(task: str, src_u8: np.ndarray, sid: str, pm: pd.DataFrame) -> dict[int, np.ndarray]:
    """Evaluator inputs for each sigma (float32 HxWx1 in [0, 1]); noisy ones regenerated and hash-checked."""
    from hypergan_exp.evaluation.corruptions import apply_corruption, paper_corruption_cases
    cases = {c.severity_order: c for c in paper_corruption_cases() if c.axis == "gaussian"}
    src = src_u8.astype(np.float32) / np.float32(255)
    if src.ndim == 2:
        src = src[..., None]
    out = {}
    rows = pm[pm.source_unit_id.astype(str) == sid]
    for sigma, order in SIGMA_ORDER.items():
        r = rows[rows.severity_order == order].iloc[0]
        if abs(float(r.severity_8bit) - sigma) > 1e-6:
            raise ValueError(f"severity mapping mismatch: order {order} has sigma {r.severity_8bit}, expected {sigma}")
        if order == 0:
            out[sigma] = src
            continue
        parts = str(r.key_material).split("|")
        res = apply_corruption(src, cases[order], dataset=parts[0], protocol_version=parts[1], source_unit_id=sid,
                               replicate=0)
        if array_sha256(res.image) != r.corrupted_input_array_sha256:
            raise ValueError(f"corrupted input hash mismatch {task} {sid} sigma={sigma}")
        out[sigma] = np.asarray(res.image, dtype=np.float32)
    return out


def load_prediction(task: str, arm: str, seed: int, r) -> np.ndarray:
    from hypergan_exp.evaluation.post_m4_lpips import _load_prediction
    p = _load_prediction(run_dir(task, arm, seed) / "artifacts" / r.prediction_artifact_relpath,
                         expected_sha256=str(r.prediction_artifact_sha256))
    p = np.asarray(p, dtype=np.float64)
    return p[..., 0] if p.ndim == 3 else p
