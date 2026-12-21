# HypTorch state used by the transfer study

The transfer study runs on HypTorch (`https://github.com/lowoncuties/HypTorch`) at commit
`324eec1d17710de7dcddbc4c7bd1092af10f5b71` plus the changes in `hyptorch_feature_curvature_knob.patch`.

## 1. What the patch adds

| File | Change |
|---|---|
| `src/hyptorch/models/reduced.py` | new: `ReducedPoincareUNet`, the Poincaré U-Net in origin-tangent coordinates with the curvature knob R (curvature c = c₁R², feature radius m = m₁R), the flat endpoint at R = 0 and switches for the bias tie and the feature down-scaling; `free_bias_` |
| `src/hyptorch/models/__init__.py` | exports the two names |
| `tests/test_models_reduced.py` | new, 19 tests: equality with `PoincareUNet` in float64 and float32, the convolution against a NumPy transcription of the HNN++ equations at R = 0.25, 1 and 2, the flat limit, the flat endpoint as a Euclidean convolution, negative controls |
| `tests/test_public_api.py` | the two names added to the list of public model names |

## 2. Applying it

Run from the root of HypFlatGAN.

```bash
git clone https://github.com/lowoncuties/HypTorch.git third_party/HypTorch
(
    cd third_party/HypTorch
    git checkout --detach 324eec1d17710de7dcddbc4c7bd1092af10f5b71
    git apply ../../transfer/hyptorch/hyptorch_feature_curvature_knob.patch
)
```

Use the [transfer environment](../README.md) and run
`python -m pytest -q third_party/HypTorch/tests/test_models_reduced.py` to check the patch.

## 3. Source hash

Every run records the SHA-256 of the HypTorch source it imported (`run.json`, `hyptorch.source_sha256`): the
hash of the sorted `sha256  path` lines of `src/hyptorch/**/*.py` (`code/train/provenance.py`, `tree_sha256`).
The patched tree gives `40573d1cc56e` (first twelve digits), the value in every run of the transfer study.
