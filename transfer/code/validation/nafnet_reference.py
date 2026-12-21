"""The public reference implementation of NAFNet, loaded from its source for comparison (never for training).

``load_reference(root)`` reads two files of a checkout of ``megvii-research/NAFNet`` (MIT licence) at the pinned
commit (``models.nafnet.REFERENCE_COMMIT``) and returns its classes ``NAFNet``, ``NAFBlock`` and ``LayerNorm2d``.
Only the class definitions are executed; the package around them (data loading, training) is not imported.

``python -m validation.nafnet_reference --root <checkout>`` writes ``validation/fixtures/nafnet_reference.npz``:
outputs and gradients of the reference network for parameters and inputs that ``reference_case`` rebuilds from a
seed, so the comparison also runs where the checkout is absent.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.nafnet import REFERENCE_COMMIT, NAFNetBody

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(os.environ.get("NAFNET_ROOT", HERE.parents[2] / "third_party" / "NAFNet"))
FIXTURE = HERE / "fixtures" / "nafnet_reference.npz"
SOURCES = {"basicsr/models/archs/arch_util.py": ("LayerNormFunction", "LayerNorm2d"),
           "basicsr/models/archs/NAFNet_arch.py": ("SimpleGate", "NAFBlock", "NAFNet")}
# name -> network configuration and input size (N, H, W); "small" also covers a size that needs padding.
CASES = {
    "small": {"width": 4, "enc_blk_nums": (1, 2), "middle_blk_num": 2, "dec_blk_nums": (1, 1), "shape": (2, 12, 20)},
    "small_padded": {"width": 4, "enc_blk_nums": (1, 2), "middle_blk_num": 2, "dec_blk_nums": (1, 1), "shape": (1, 10, 13)},
    "width32": {"width": 32, "enc_blk_nums": (2, 2, 4, 8), "middle_blk_num": 12, "dec_blk_nums": (2, 2, 2, 2), "shape": (1, 32, 48)},
}


def reference_commit(root: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def load_reference(root: Path = DEFAULT_ROOT) -> dict[str, type]:
    namespace: dict[str, object] = {"torch": torch, "nn": nn, "F": F}
    for relative, names in SOURCES.items():
        tree = ast.parse((Path(root) / relative).read_text(encoding="utf-8"))
        chosen = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
        if len(chosen) != len(names):
            raise RuntimeError(f"{relative}: expected the classes {names}")
        exec(compile(ast.Module(body=chosen, type_ignores=[]), str(Path(root) / relative), "exec"), namespace)  # noqa: S102
    return {name: namespace[name] for names in SOURCES.values() for name in names}


def reference_case(name: str) -> tuple[NAFNetBody, torch.Tensor]:
    """The unscaled network of a case with seeded random parameters (float64), and its input.

    Every parameter is random, the gains, shifts and branch scales included, so no part of the network is at
    its neutral initial value.
    """

    case = CASES[name]
    model = NAFNetBody(1, 1, case["width"], case["enc_blk_nums"], case["middle_blk_num"], case["dec_blk_nums"], dtype=torch.float64)
    generator = torch.Generator().manual_seed(sum(name.encode()))
    with torch.no_grad():
        for parameter_name, parameter in model.named_parameters():
            sample = torch.randn(parameter.shape, generator=generator, dtype=torch.float64)
            if parameter_name.endswith((".beta", ".gamma")):
                parameter.copy_(0.5 * sample)
            elif "norm" in parameter_name and parameter_name.endswith(".weight"):
                parameter.copy_(1.0 + 0.3 * sample)
            elif parameter.ndim == 4:
                fan_in = parameter.shape[1] * parameter.shape[2] * parameter.shape[3]
                parameter.copy_(sample / fan_in**0.5)
            else:
                parameter.copy_(0.2 * sample)
    count, height, width = case["shape"]
    image = torch.rand((count, 1, height, width), generator=generator, dtype=torch.float64)
    return model, image


def reference_values(name: str, classes: dict[str, type]) -> dict[str, np.ndarray]:
    """Output of the reference network and, for the small cases, its gradients (loss: mean squared output)."""

    case = CASES[name]
    model, image = reference_case(name)
    reference = classes["NAFNet"](img_channel=1, width=case["width"], middle_blk_num=case["middle_blk_num"],
                                  enc_blk_nums=list(case["enc_blk_nums"]), dec_blk_nums=list(case["dec_blk_nums"])).double()
    reference.load_state_dict(model.state_dict(), strict=True)
    values: dict[str, np.ndarray] = {}
    if name == "width32":
        with torch.no_grad():
            values[f"{name}__output"] = reference(image).numpy()
        return values
    image.requires_grad_(True)
    output = reference(image)
    gradients = torch.autograd.grad(output.square().mean(), [image, *reference.parameters()])
    values[f"{name}__output"] = output.detach().numpy()
    values[f"{name}__grad_input"] = gradients[0].numpy()
    for (parameter_name, _), gradient in zip(reference.named_parameters(), gradients[1:], strict=True):
        values[f"{name}__grad__{parameter_name}"] = gradient.numpy()
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    arguments = parser.parse_args()
    root = Path(arguments.root)
    commit = reference_commit(root)
    if commit != REFERENCE_COMMIT:
        raise SystemExit(f"the checkout is at {commit}, the pinned commit is {REFERENCE_COMMIT}")
    classes = load_reference(root)
    values: dict[str, np.ndarray] = {}
    for name in CASES:
        values.update(reference_values(name, classes))
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FIXTURE, commit=np.array(commit), torch_version=np.array(torch.__version__), **values)
    print(f"wrote {FIXTURE} ({len(values)} arrays) from commit {commit}")


if __name__ == "__main__":
    main()
