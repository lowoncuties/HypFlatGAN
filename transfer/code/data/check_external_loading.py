"""Load the test sets through the dataset wrapper with checksum verification (CPU)."""
import json
import sys

import pandas as pd
import torch

from data import layout
from data.torch_datasets import degraded_test_dataset

out = {}
for name, step in (("jsrt_bone_anchor", 1), ("szch_des", 1), ("lodopab_ct_external", 97), ("fastmri_knee_external", 89)):
    manifest = layout.external_test_manifest(name)
    dataset = degraded_test_dataset(manifest, layout.external_image_root(name), verify_checksums=True)
    frame = pd.read_parquet(manifest)
    shapes, levels, bits = set(), {}, set()
    lo, hi = 1.0, 0.0
    for index in range(0, len(dataset), step):
        item = dataset[index]
        assert item["source"].dtype == torch.float32 and item["source"].shape == item["target"].shape
        shapes.add(tuple(item["source"].shape))
        levels[item["level"]] = levels.get(item["level"], 0) + 1
        lo, hi = min(lo, float(item["target"].min())), max(hi, float(item["target"].max()))
        # every value is a multiple of 1/255
        assert torch.equal((item["target"] * 255).round() / 255, item["target"])
    out[name] = {"rows": len(dataset), "rows_loaded_with_checksums": len(range(0, len(dataset), step)),
                 "units": int(frame["patient_id"].nunique()), "shapes": sorted(shapes), "levels_loaded": levels,
                 "target_min_max": [lo, hi]}
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=2, sort_keys=True)
