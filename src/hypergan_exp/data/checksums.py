"""Raw-byte, canonical-pixel, and exact-duplicate audit utilities."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_pixel_sha256(values: object) -> str:
    """Hash dtype, shape, and canonical little-endian contiguous pixel bytes."""

    array = np.asarray(values)
    if array.dtype.hasobject:
        raise TypeError("object arrays cannot be canonical pixel data")
    dtype = array.dtype.newbyteorder("<")
    canonical = np.ascontiguousarray(array.astype(dtype, copy=False))
    header = json.dumps(
        {"dtype": dtype.str, "shape": list(canonical.shape)},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    digest = hashlib.sha256(b"hypergan-canonical-pixels-v1\0")
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class DuplicateFinding:
    hash_kind: str
    digest: str
    sample_ids: tuple[str, ...]
    partitions: tuple[str, ...]
    crosses_partition: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def exact_duplicate_findings(
    rows: Iterable[Mapping[str, object]],
    *,
    digest_field: str,
    hash_kind: str,
) -> tuple[DuplicateFinding, ...]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        digest = row.get(digest_field)
        if digest is not None and str(digest):
            grouped[str(digest)].append(row)
    findings = []
    for digest, members in sorted(grouped.items()):
        if len(members) < 2:
            continue
        sample_ids = tuple(sorted(str(member["sample_id"]) for member in members))
        partitions = tuple(sorted({str(member["partition"]) for member in members}))
        findings.append(
            DuplicateFinding(
                hash_kind=hash_kind,
                digest=digest,
                sample_ids=sample_ids,
                partitions=partitions,
                crosses_partition=len(partitions) > 1,
            )
        )
    return tuple(findings)
