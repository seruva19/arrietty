import hashlib
import io

import pytest

from arrietty import musemorphose_assets as assets


def test_download_rejects_same_size_tampering_and_preserves_existing(monkeypatch, tmp_path):
    expected = b"released bytes"
    monkeypatch.setattr(assets, "EXPECTED_BYTES", len(expected))
    monkeypatch.setattr(assets, "EXPECTED_SHA256", hashlib.sha256(expected).hexdigest())
    target = assets.weights_path(tmp_path, "musemorphose-base")
    target.parent.mkdir(parents=True)
    target.write_bytes(expected)
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"x" * len(expected)))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        assets.download_musemorphose_checkpoints(tmp_path, "musemorphose-base")
    assert target.read_bytes() == expected
    assert not target.with_suffix(target.suffix + ".part").exists()
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(expected))
    assets.download_musemorphose_checkpoints(tmp_path, "musemorphose-base")
    assets.verify_musemorphose_checkpoint(target)
