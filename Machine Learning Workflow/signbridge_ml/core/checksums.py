"""SHA-256 verification utilities for frozen ML model artifacts."""
from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required ML artifact not found: {path}")
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"Artifact checksum mismatch for {path.name}: expected {expected_sha256}, got {actual}")
    return actual
