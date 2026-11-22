"""Small exclusive-write helpers for immutable experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_text_exclusive(path: str | Path, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return target


def write_json_exclusive(path: str | Path, value: Any) -> Path:
    return write_text_exclusive(
        path,
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )
