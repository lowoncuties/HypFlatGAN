"""Post hoc bone-suppression metric on JSRT (definition in README.md). CPU only, evaluation server.

Usage (needs predictions and data under HYPERGAN_SHARED_ROOT):
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=$HJ/src:$FE/src \
      python server_bone_metric.py OUTDIR [workers]
Writes thresholds.json, per_image.csv (arms x seeds x sigma x threshold x image), inputs.csv (identity
and noisy-input references) and validation_v2.json (loop-based recomputation of one image window).
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

HG = Path(os.environ.get("HYPERGAN_SHARED_ROOT", "shared"))
EVAL0 = HG / "post-m4-generator-confirmatory-v2/evaluation"
FLAT = HG / "followup_r1/flat_v1/evaluation"
AUG = HG / "followup_r1/noiseaug_v1/evaluation"
BF = HG / "followup_r1/biasfree_v1/evaluation"
TRAIN_ROOT = Path(os.environ.get("HGC_DATA", "data/raw")) / "jsrt_bone"
TRAIN_MAN = HG / "manifests/jsrt_bone/confirmatory_outer_fold0_train_v1.parquet"
TEST_ROOT = HG / "m7-confirmatory-v1/locked_test/jsrt_bone/data"
TEST_MAN = HG / "m7-confirmatory-v1/locked_test/jsrt_bone/manifest.parquet"
SEEDS = (1001, 1002, 1003)
SIGMA_ORDER = {0: 0, 15: 3, 35: 5, 50: 6, 75: 7}
PERCENTILES = (70, 80, 90)
ARMS = {
    "E/E": lambda s: EVAL0 / f"jsrt_bone_ee_m7_generator_confirmatory_fold0_seed{s}",
    "H/E": lambda s: EVAL0 / f"jsrt_bone_he_m7_generator_confirmatory_fold0_seed{s}",
    "C0": lambda s: FLAT / f"jsrt_bone_he_followup_r1c_r0_fold0_seed{s}",
    "C1": lambda s: FLAT / f"jsrt_bone_he_followup_r1c_r1reduced_fold0_seed{s}",
    "A1": lambda s: FLAT / f"jsrt_bone_he_followup_r1c_a1freebias_fold0_seed{s}",
    "A2": lambda s: FLAT / f"jsrt_bone_he_followup_r1c_a2stdscale_fold0_seed{s}",
    "A3": lambda s: FLAT / f"jsrt_bone_he_followup_r1c_a3kaiming_fold0_seed{s}",
    "A4": lambda s: FLAT / f"jsrt_bone_he_followup_r1c_a4euclidend_fold0_seed{s}",
    "H/E+aug": lambda s: FLAT / f"jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed{s}",
    "E/E+aug": lambda s: AUG / f"jsrt_bone_ee_followup_r1_noiseaug_fold0_seed{s}",
    "zero-bias": lambda s: BF / f"jsrt_bone_ee_followup_r1_biasfree_fold0_seed{s}",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a); h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def measures(out: np.ndarray, src_u8: np.ndarray, tgt_u8: np.ndarray, k: int) -> dict:
    """Region = bone signal (tgt_u8 - src_u8) > k, in 8-bit codes; bones are darker in the radiograph
    than in the bone-suppressed target in this dataset's intensity convention. out in [0, 1]; 2-D."""
    bone = tgt_u8.astype(np.int32) - src_u8.astype(np.int32)
    region = bone > k
    tgt = tgt_u8.astype(np.float64) / 255.0
    src = src_u8.astype(np.float64) / 255.0
    err = out.astype(np.float64) - tgt
    num = float(np.abs(err[region]).sum())
    den = float(np.abs(src - tgt)[region].sum())
    mse_in = float(np.mean(err[region] ** 2)) if region.any() else float("nan")
    mse_out = float(np.mean(err[~region] ** 2)) if (~region).any() else float("nan")
    mse_full = float(np.mean(err ** 2))
    db = lambda m: 10.0 * np.log10(1.0 / m) if m > 0 else float("inf")  # noqa: E731
    return dict(region_frac=float(region.mean()), num=num, den=den, ratio=num / den if den > 0 else float("nan"),
                psnr_in=db(mse_in), psnr_out=db(mse_out), psnr_full=db(mse_full))


def measures_loop(out: np.ndarray, src_u8: np.ndarray, tgt_u8: np.ndarray, k: int) -> dict:
    """Independent plain-Python recomputation (V2) on a small window."""
    num = den = sin = sout = 0.0
    nin = nout = 0
    h, w = out.shape
    for i in range(h):
        for j in range(w):
            s = int(src_u8[i, j]); t = int(tgt_u8[i, j]); o = float(out[i, j])
            e = o - t / 255.0
            if t - s > k:
                num += abs(e); den += abs(s / 255.0 - t / 255.0); sin += e * e; nin += 1
            else:
                sout += e * e; nout += 1
    import math
    return dict(ratio=num / den if den else float("nan"),
                psnr_in=10 * math.log10(nin / sin) if nin and sin else float("nan"),
                psnr_out=10 * math.log10(nout / sout) if nout and sout else float("nan"))


def decode(root: Path, rel: str, sha: str) -> np.ndarray:
    from hypergan_exp.data.real import _decode_verified
    return _decode_verified(root / rel, 1, sha)[..., 0]


def load_pred(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        a = np.array(im, copy=True)
    if a.shape != (2048, 2048) or a.dtype != np.uint16:
        raise ValueError(f"unexpected prediction encoding {path}: {a.shape} {a.dtype}")
    return a.astype(np.float64) / 65535.0


def thresholds() -> dict:
    man = pd.read_parquet(TRAIN_MAN)
    assert len(man) == 191 and set(man.partition) == {"train"}, "unexpected training manifest"
    hist = np.zeros(511, dtype=np.int64)  # bone signal target - radiograph, -255..255
    for r in man.itertuples():
        d = decode(TRAIN_ROOT, r.target_relpath, r.target_sha256).astype(np.int32) - \
            decode(TRAIN_ROOT, r.source_relpath, r.source_sha256).astype(np.int32)
        hist += np.bincount((d + 255).ravel(), minlength=511)
    cdf = np.cumsum(hist) / hist.sum()
    out = {"n_images": int(len(man)), "n_pixels": int(hist.sum()),
           "fraction_bone_le_0": float(cdf[255]),
           "rule": "bone = target - radiograph (8-bit codes); k = smallest code with CDF(k) >= q; region = bone > k"}
    for q in PERCENTILES:
        out[f"p{q}_code"] = int(np.searchsorted(cdf, q / 100.0) - 255)
    out["hist_codes_-10_to_40"] = {int(c): int(hist[c + 255]) for c in range(-10, 41)}
    return out


def test_images() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    man = pd.read_parquet(TEST_MAN)
    assert len(man) == 50
    return {str(r.source_unit_id): (decode(TEST_ROOT, r.source_relpath, r.source_sha256),
                                    decode(TEST_ROOT, r.target_relpath, r.target_sha256)) for r in man.itertuples()}


def run_job(args: tuple[str, int, dict]) -> list[dict]:
    arm, seed, ks = args
    rd = ARMS[arm](seed) / "artifacts"
    pm = pd.read_parquet(rd / "prediction_manifest.parquet")
    tm = pd.read_parquet(rd / "test_metrics.parquet")
    pm = pm[(pm.corruption_axis == "gaussian") & (pm.replicate == 0) & pm.severity_order.isin(list(SIGMA_ORDER.values()))]
    tm = tm[(tm.corruption_axis == "gaussian") & (tm.replicate == 0)].set_index(["source_unit_id", "severity_order"]).psnr_db
    imgs = test_images()
    rows = []
    for r in pm.itertuples():
        path = rd / r.prediction_artifact_relpath
        if file_sha256(path) != r.prediction_artifact_sha256:
            raise ValueError(f"prediction checksum mismatch {path}")
        out = load_pred(path)
        src_u8, tgt_u8 = imgs[str(r.source_unit_id)]
        sigma = [s for s, o in SIGMA_ORDER.items() if o == int(r.severity_order)][0]
        for q, k in ks.items():
            m = measures(out, src_u8, tgt_u8, k)
            rows.append(dict(arm=arm, seed=seed, run=ARMS[arm](seed).name, source_unit_id=str(r.source_unit_id),
                             sigma=sigma, threshold=q, **m,
                             psnr_eval=float(tm.loc[(r.source_unit_id, int(r.severity_order))])))
    return rows


def inputs_job(ks: dict) -> list[dict]:
    """Identity map and noisy inputs (regenerated with the evaluator's corruption, hash-checked)."""
    from hypergan_exp.evaluation.corruptions import apply_corruption, paper_corruption_cases
    rd = ARMS["H/E"](1001) / "artifacts"
    pm = pd.read_parquet(rd / "prediction_manifest.parquet")
    pm = pm[(pm.corruption_axis == "gaussian") & (pm.replicate == 0) & pm.severity_order.isin(list(SIGMA_ORDER.values()))]
    cases = {(c.axis, c.severity_order): c for c in paper_corruption_cases()}
    imgs = test_images()
    rows = []
    for r in pm.itertuples():
        src_u8, tgt_u8 = imgs[str(r.source_unit_id)]
        src = (src_u8.astype(np.float32) / np.float32(255))[..., None]
        parts = str(r.key_material).split("|")
        res = apply_corruption(src, cases[("gaussian", int(r.severity_order))], dataset=parts[0],
                               protocol_version=parts[1], source_unit_id=str(r.source_unit_id), replicate=0)
        if array_sha256(res.image) != r.corrupted_input_array_sha256:
            raise ValueError(f"corrupted input hash mismatch {r.source_unit_id} {r.severity_order}")
        sigma = [s for s, o in SIGMA_ORDER.items() if o == int(r.severity_order)][0]
        for q, k in ks.items():
            m = measures(np.asarray(res.image)[..., 0], src_u8, tgt_u8, k)
            rows.append(dict(arm="noisy input" if sigma else "identity", seed=0, run="input",
                             source_unit_id=str(r.source_unit_id), sigma=sigma, threshold=q, **m))
    return rows


def validate_v2(k: int) -> dict:
    rd = ARMS["C0"](1001) / "artifacts"
    pm = pd.read_parquet(rd / "prediction_manifest.parquet")
    r = pm[(pm.corruption_axis == "gaussian") & (pm.severity_order == 7) & (pm.replicate == 0)].iloc[0]
    out = load_pred(rd / r.prediction_artifact_relpath)
    src_u8, tgt_u8 = test_images()[str(r.source_unit_id)]
    win = (slice(900, 1060), slice(500, 660))  # a window across the right lung field and ribs
    vec = measures(out[win], src_u8[win], tgt_u8[win], k)
    loop = measures_loop(out[win], src_u8[win], tgt_u8[win], k)
    return dict(image=str(r.source_unit_id), window=[900, 1060, 500, 660], k=k,
                vectorized={x: vec[x] for x in ("ratio", "psnr_in", "psnr_out")}, loop=loop,
                max_abs_diff=max(abs(vec[x] - loop[x]) for x in loop))


def main() -> None:
    outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    th = thresholds()
    (outdir / "thresholds.json").write_text(json.dumps(th, indent=2))
    ks = {q: th[f"p{q}_code"] for q in PERCENTILES}
    print("thresholds (8-bit code units):", ks, flush=True)
    for arm in ARMS:
        for s in SEEDS:
            if not (ARMS[arm](s) / "artifacts/prediction_manifest.parquet").is_file():
                raise FileNotFoundError(f"missing predictions for {arm} seed {s}")
    (outdir / "validation_v2.json").write_text(json.dumps(validate_v2(ks[80]), indent=2))
    jobs = [(arm, s, ks) for arm in ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut_inp = pool.submit(inputs_job, ks)
        rows = [row for part in pool.map(run_job, jobs) for row in part]
        inp = fut_inp.result()
    pd.DataFrame(rows).to_csv(outdir / "per_image.csv", index=False)
    pd.DataFrame(inp).to_csv(outdir / "inputs.csv", index=False)
    print(f"wrote {len(rows)} prediction rows and {len(inp)} input rows to {outdir}", flush=True)


if __name__ == "__main__":
    main()
