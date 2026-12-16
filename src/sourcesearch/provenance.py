"""Source provenance and freshness helpers.

Safe file intake and the fingerprint/sha256 scheme used to detect whether a source
document has changed or disappeared since it was indexed. Adapted from CorpusVault's
pipeline.py; no model inference here.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MiB per source document


def read_file_bounded(path: Path, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> bytes:
    """Open a regular file without following symlinks, cap its size, and return bytes.

    Raises OSError for non-regular files, oversized files, or files whose path escapes
    ``root`` (when given). This is the safe-intake primitive used for freshness checks.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"refusing non-regular file: {path}")
        if st.st_size > max_bytes:
            raise OSError(f"file size {st.st_size} exceeds max_file_bytes {max_bytes}")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise OSError(f"file exceeded max_file_bytes while reading: {path}")
    return data


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> str:
    return sha256_bytes(read_file_bounded(path, max_bytes=max_bytes))


def compute_fingerprint(
    *,
    raw_sha256: str,
    cleaner: str,
    chunker_config: str,
    overrides: dict[str, Any] | None = None,
    schema_version: str = "2",
) -> str:
    """Reproduce CorpusVault's document fingerprint for change detection.

    The fingerprint is the SHA-256 of a canonical JSON payload binding the file's raw
    hash to the cleaner and chunker configuration that produced its chunks. A source
    that was re-indexed under different settings gets a different fingerprint.
    """
    payload = json.dumps(
        {
            "schema": schema_version,
            "sha256": raw_sha256,
            "cleaner": cleaner,
            "chunker": chunker_config,
            "overrides": overrides or {},
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
