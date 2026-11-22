"""Immutable run-directory creation and append-preserving run registry."""

from __future__ import annotations

import fcntl
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RUN_STATUSES = {
    "PLANNED",
    "RUNNING",
    "COMPLETED",
    "FAILED_NUMERICAL",
    "FAILED_HARDWARE",
    "FAILED_DATA",
    "INVALID_PROTOCOL",
    "CANCELLED",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_run_directory(
    root: str | Path,
    *,
    dataset: str,
    protocol: str,
    model: str,
    loss: str,
    run_id: str,
) -> Path:
    path = Path(root) / dataset / protocol / model / loss / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


@dataclass(frozen=True)
class RunRegistryRecord:
    run_id: str
    protocol_version: str
    mode: str
    dataset: str
    fold: int | None
    model_id: str
    seed: int
    status: str
    start_time: str
    end_time: str | None
    experiment_commit: str | None
    hyperjax_commit: str
    config_hash: str
    split_hash: str
    data_hash: str
    checkpoint_hash: str | None
    failure_reason: str | None
    notes: str | None

    def __post_init__(self) -> None:
        if self.status not in RUN_STATUSES:
            raise ValueError(f"invalid run status: {self.status}")


def append_registry_record(path: str | Path, record: RunRegistryRecord) -> None:
    """Append exactly one immutable row while serializing concurrent writers."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = pd.read_parquet(target) if target.exists() else pd.DataFrame()
        if not existing.empty and record.run_id in set(existing["run_id"]):
            raise ValueError(f"run_id already exists in registry: {record.run_id}")
        updated = pd.concat(
            [existing, pd.DataFrame([asdict(record)])], ignore_index=True
        )
        temporary = target.with_suffix(target.suffix + ".tmp")
        updated.to_parquet(temporary, index=False)
        temporary.replace(target)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
