"""Versions of the environment on this server, as JSON (no GPU is used).

``CUDA_VISIBLE_DEVICES= python -m validation.environment_record --output <json>``

Interpreter, PyTorch build, CUDA runtime and cuDNN of the wheel, the main packages, the lock file and its hash,
the kernel and C library, and what ``nvidia-smi`` reports (driver, GPU models).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from train.provenance import code_version, hyptorch_version, sha256_file


def _smi(query: str) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    import geoopt
    import numpy
    import pandas
    import PIL
    import pyarrow
    import scipy
    import torch
    import yaml

    lock = os.environ.get("WCH_ENV_LOCK")
    record = {
        "hostname": platform.node(), "platform": platform.platform(), "libc": " ".join(platform.libc_ver()),
        "python": sys.version.split()[0], "executable": sys.executable,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__, "pyarrow": pyarrow.__version__,
        "pillow": PIL.__version__, "pyyaml": yaml.__version__, "geoopt": geoopt.__version__,
        "lock_file": lock, "lock_sha256": sha256_file(lock) if lock and Path(lock).is_file() else None,
        "driver": sorted(set(_smi("driver_version"))), "gpus": _smi("name"),
        "code": code_version(), "hyptorch": hyptorch_version(),
    }
    Path(arguments.output).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: record[key] for key in ("hostname", "python", "torch", "cuda_runtime", "cudnn", "driver", "gpus", "lock_sha256")}))


if __name__ == "__main__":
    main()
