"""Learning-rate selection of the standard Euclidean U-Net from its three tuning runs (x0.3, x1, x3 of the E/E rate).

Rule, fixed before the tuning runs:
  * score = mean clean PSNR over the 38 validation radiographs of the tuning split;
  * a candidate whose score does not exceed the identity map on the same radiographs is excluded, and so is a
    tuning run that failed;
  * the highest score wins; differences below 0.05 dB are ties, broken in favour of x1, then the smaller rate;
  * if every candidate is excluded, x1 is used.

Inputs: results/euclidean_baselines/<run_id>_validation_metrics.parquet (the evaluator's validation output of each
tuning run). The identity-map score needs the JSRT images (data/README.md): with --identity-from-data it is computed
with the evaluator's checksum-verified loader; otherwise the value recorded in lr_selection.json is used.

Usage (from the repository root):
    python analysis/euclidean_baselines/select_learning_rate.py [--identity-from-data]
Prints the selection and compares it with results/euclidean_baselines/lr_selection.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results" / "euclidean_baselines"
RATES = {"lrx03": 6.0e-05, "lrx1": 2.0e-04, "lrx3": 6.0e-04}
ORDER = ["lrx1", "lrx03", "lrx3"]  # tie-break: x1, then the smaller rate
TIE = 0.05


def identity_score() -> float:
    from hypergan_exp.data.real import _decode_verified  # the evaluator's loader (needs PYTHONPATH=src)

    frame = pd.read_parquet(REPO / "data/manifests/jsrt_bone/a10_lr_tuning_fold0_v1.parquet")
    root = REPO / "data/raw/jsrt_bone"
    scores = []
    for r in frame[frame.partition == "validation"].sort_values("sample_id").itertuples():
        a = _decode_verified(root / r.source_relpath, 1, r.source_sha256).astype(np.float64) / 255.0
        b = _decode_verified(root / r.target_relpath, 1, r.target_sha256).astype(np.float64) / 255.0
        scores.append(10.0 * math.log10(1.0 / float(np.mean((a - b) ** 2))))
    return float(np.mean(scores))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--identity-from-data", action="store_true")
    args = p.parse_args()
    record = json.loads((RES / "lr_selection.json").read_text())
    identity = identity_score() if args.identity_from_data else record["identity_mean_psnr_db"]
    scores = {}
    for tag in RATES:
        path = RES / f"jsrt_bone_ee_followup_r1c_stdunet_{tag}_tune_fold0_seed1001_validation_metrics.parquet"
        if not path.exists():  # a failed tuning run has no score and is excluded
            scores[tag] = None
            continue
        clean = pd.read_parquet(path).query("severity_order == 0")
        scores[tag] = float(clean.groupby("independent_unit_id").psnr_db.mean().mean())
    eligible = [t for t in RATES if scores[t] is not None and scores[t] > identity]
    if eligible:
        best = max(scores[t] for t in eligible)
        selected = next(t for t in ORDER if t in eligible and best - scores[t] < TIE)
    else:
        selected = "lrx1"
    print(json.dumps({"selected": selected, "learning_rate": RATES[selected], "scores_mean_clean_psnr_db": scores,
                      "identity_mean_psnr_db": identity, "eligible": eligible}, indent=2))
    expected = record["scores_mean_clean_psnr_db"]
    if (selected != record["selected"] or RATES[selected] != record["learning_rate"]
            or eligible != record["eligible"]
            or any(scores[t] is None or abs(scores[t] - expected[t]) >= 1e-9 for t in RATES)):
        raise SystemExit("Tuning results differ from the recorded selection.")
    print("Matches the recorded selection.")


if __name__ == "__main__":
    main()
