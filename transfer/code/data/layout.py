"""Dataset names and paths to prepared data, relative to the repository root."""

from __future__ import annotations

SERVER_ROOT = "."

# dataset name -> folder under data/prepared
DATASETS = {
    "mayo_ldct_abdomen": "mayo_ldct_abdomen",
    "mayo_ldct_chest": "mayo_ldct_chest",
    "m4raw_denoise": "m4raw_denoise",
    "ct2xr_bone": "ct2xr_bone",
}
# test-only set: the locked JSRT test radiographs of the first study under the radiograph noise ladder
JSRT_ANCHOR = f"{SERVER_ROOT}/data/prepared/jsrt_bone_anchor"
JSRT_ANCHOR_MANIFEST = f"{JSRT_ANCHOR}/manifests/jsrt_bone_anchor_test.parquet"
# test-only external sets (no network is trained on them): name -> training dataset whose networks are tested
EXTERNAL_TESTS = {
    "jsrt_bone_anchor": "ct2xr_bone",
    "szch_des": "ct2xr_bone",
    "lodopab_ct_external": "mayo_ldct_chest",
    "fastmri_knee_external": "m4raw_denoise",
}
SPLITS = ("A", "B")


def prepared(dataset: str, root: str = SERVER_ROOT) -> str:
    return f"{root}/data/prepared/{DATASETS[dataset]}"


def image_root(dataset: str, root: str = SERVER_ROOT) -> str:
    return f"{prepared(dataset, root)}/data"


def train_manifest(dataset: str, split: str = "A", root: str = SERVER_ROOT) -> str:
    return f"{prepared(dataset, root)}/manifests/{dataset}_split{split.upper()}_train.parquet"


def test_manifest(dataset: str, split: str = "A", root: str = SERVER_ROOT) -> str:
    return f"{prepared(dataset, root)}/manifests/{dataset}_split{split.upper()}_test.parquet"


def external_image_root(name: str, root: str = SERVER_ROOT) -> str:
    if name not in EXTERNAL_TESTS:
        raise KeyError(name)
    return f"{root}/data/prepared/{name}/data"


def external_test_manifest(name: str, root: str = SERVER_ROOT) -> str:
    if name not in EXTERNAL_TESTS:
        raise KeyError(name)
    return f"{root}/data/prepared/{name}/manifests/{name}_test.parquet"
