from __future__ import annotations

import hashlib
from typing import BinaryIO


def sha256_stream(stream: BinaryIO) -> str:
    """Hash the remaining bytes of a binary stream."""
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()
