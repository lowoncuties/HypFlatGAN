"""Independent check of the noise reference of the fastMRI external set, on the prepared M4Raw files.

The preparer derives the noise of one M4Raw repetition from k-space (per coil, measured positions) and expresses
it relative to the M4Raw intensity scale. Here the same quantity is measured in the image domain, on the 8-bit
files the networks train on: the difference of two single-repetition images of the same slice, divided by
sqrt(2), over tissue pixels (reference at least 64 grey levels, no image at the ends of the grey range).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

prepared, fastmri_report, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
relative = json.loads(fastmri_report.read_text())["m4raw_noise_reference"]["relative_noise_median"]
frame = pd.read_parquet(prepared / "manifests" / "m4raw_denoise_splitA_train.parquet")
frame = frame[frame["partition"] == "train"]
groups = sorted(frame.groupby(["patient_id", "contrast"]).groups)[::4]          # every fourth subject-contrast
load = lambda rel: np.array(Image.open(prepared / "data" / rel)).astype(np.float64)
per_volume, by_contrast = [], {}
for subject, contrast in groups:
    rows = frame[(frame["patient_id"] == subject) & (frame["contrast"] == contrast)]
    squares, count = 0.0, 0
    for sample, slice_rows in rows.groupby("sample_id"):
        first = slice_rows[slice_rows["repetition"] == 1].iloc[0]
        second = slice_rows[slice_rows["repetition"] == 2].iloc[0]
        a, b, target = load(first["source_relpath"]), load(second["source_relpath"]), load(first["target_relpath"])
        tissue = (target >= 64) & (a > 0) & (a < 255) & (b > 0) & (b < 255)
        squares += float(((a - b)[tissue] ** 2).sum())
        count += int(tissue.sum())
    sigma = float(np.sqrt(squares / count / 2.0))
    per_volume.append(sigma)
    by_contrast.setdefault(contrast, []).append(sigma)
result = {"volumes": len(per_volume), "selection": "every fourth subject-contrast of the split A training partition",
          "pixels": "reference >= 64 grey levels and both repetitions strictly inside 0..255",
          "image_domain_noise_grey_levels_median": float(np.median(per_volume)),
          "image_domain_noise_grey_levels_min_max": [float(np.min(per_volume)), float(np.max(per_volume))],
          "image_domain_noise_by_contrast_median": {c: float(np.median(v)) for c, v in sorted(by_contrast.items())},
          "kspace_derived_noise_grey_levels": 255.0 * relative,
          "image_over_kspace": float(np.median(per_volume) / (255.0 * relative))}
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(result)
