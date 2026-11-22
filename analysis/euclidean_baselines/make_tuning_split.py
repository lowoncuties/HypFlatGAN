"""Learning-rate tuning split of the standard Euclidean U-Net, carved from the JSRT fold-0 training manifest.

Rule: within each stratum, sort the training rows by sample_id, shuffle with numpy Generator(PCG64(20261119)) and
assign the first round(0.2 n) rows to the partition "validation"; all other rows stay "train" (153 train, 38
validation). The locked test set is not used.

Usage (from the repository root):
    python analysis/euclidean_baselines/make_tuning_split.py OUT.parquet
Compare with data/manifests/jsrt_bone/a10_lr_tuning_fold0_v1.parquet, the manifest the runs used.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data/manifests/jsrt_bone/confirmatory_outer_fold0_train_v1.parquet"
USED = REPO / "data/manifests/jsrt_bone/a10_lr_tuning_fold0_v1.parquet"

out_path = Path(sys.argv[1])
frame = pd.read_parquet(SRC)
assert (frame.partition == "train").all() and len(frame) == 191
rng = np.random.Generator(np.random.PCG64(20261119))
val = []
for _, group in frame.sort_values("sample_id").groupby("stratum", sort=True):
    ids = group.sample_id.to_numpy()
    val += list(ids[rng.permutation(len(ids))[: round(0.2 * len(ids))]])
out = frame.copy()
out.loc[out.sample_id.isin(val), "partition"] = "validation"
out.to_parquet(out_path, index=False)
digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
print("validation", len(val), "train", int((out.partition == "train").sum()))
print("sha256", digest, "(identical to the manifest used)" if digest == hashlib.sha256(USED.read_bytes()).hexdigest()
      else "(differs from the manifest used)")
