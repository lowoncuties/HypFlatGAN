"""Reproducible HyperbolicGAN experiment infrastructure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hypergan_exp.config import ExperimentConfig

__all__ = ["ExperimentConfig", "load_config"]
__version__ = "0.1.0.dev0"


def __getattr__(name: str) -> Any:
    """Load configuration symbols only when the public API requests them.

    Data-only utilities intentionally run in smaller pinned environments and
    must not inherit the full experiment dependency graph merely by importing
    a ``hypergan_exp.data`` submodule.
    """
    if name in __all__:
        from hypergan_exp.config import ExperimentConfig, load_config

        exported = {
            "ExperimentConfig": ExperimentConfig,
            "load_config": load_config,
        }
        globals().update(exported)
        return exported[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
