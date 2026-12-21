import gc
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "tests_torch"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


@pytest.fixture(scope="session")
def device() -> torch.device:
    """``WCH_TEST_DEVICE`` selects the device of the heavier comparisons (default: CPU)."""

    return torch.device(os.environ.get("WCH_TEST_DEVICE", "cpu"))


@pytest.fixture(autouse=True, scope="session")
def _trainer_numerics():
    """Every test runs under the numerical settings of a training run (``train.provenance.set_determinism``).

    Without this the comparisons in float32 depend on the GPU model and on the order of the tests: PyTorch enables
    TF32 for cuDNN convolutions by default, which lowers their precision on RTX cards, and the first test that
    trains a run switches it off for the rest of the process.
    """

    from train.provenance import set_determinism

    set_determinism()


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    """Free cached GPU memory after every test, so one large case cannot starve the next."""

    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(scope="session")
def pilot_configs(tmp_path_factory):
    from validation.make_pilot_configs import materialize

    folder = tmp_path_factory.mktemp("pilot")
    materialize(folder)
    return folder
